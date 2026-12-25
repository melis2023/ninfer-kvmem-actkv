#pragma once

// The context cache of the families with an Engine core of their own (Gemma 4, Flint,
// DeepSeek-V4.1, Hy4-Flash, Inkling 2 and Qwen3.8-Flash-Next's) past their sequences: images of
// the prefixes the sequences give up and of the prompt frontiers worth keeping, in pinned host
// pages within a budget. With a disk tier (--disk-kv-path) cold images go first to
// files there, where a restart finds them (--disk-kv-restore); without one they are dropped. The
// executor copies a sequence's state into an image's pages and back (image_bytes, save_image,
// load_image); the core decides what to keep and which image serves a prompt; the store owns the
// pages, the files and the order of use.
//
// Images share host pages. An image starts with its stable bytes: the append-only caches of its
// whole blocks of positions, block after block, which every later image of the same state repeats
// at the same place (image_stable_bytes). A sequence's lineage names the host pages whose bytes its
// device state still holds, from the last image saved from it or loaded into it; its next image
// takes those pages as they are and copies only the rest. Sharing follows the state, never equal
// tokens, so an image always loads the bytes it was saved from.
//
// One record layout serves the disk tier's files, the prefix cache file (--prefix-cache-file:
// every image, written at a clean stop and read at startup) and session slot files: a header, the
// profile the image was written for (the artifact, KV storage and whatever else gives the state
// its layout and meaning), the family's header fields past the position, the prompt's tokens and
// media units, then the image's bytes. In the prefix cache file, a record whose leading pages an
// earlier record of the file holds names that record instead of repeating them.

#include "core/host_memory.h"
#include "core/host_pages.h"
#include "core/snapshot_file.h"
#include "ninfer/base.h"
#include "ninfer/engine_options.h"
#include "ninfer/kv_cache_storage.h"
#include "ninfer/observability/execution.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/prefix_cache/tap_planner.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::runtime {

// A prompt's media unit: its soft tokens [begin, begin + count) and a key of the unit's content.
struct ContextMediaMark {
    std::uint32_t begin = 0, count = 0;
    std::uint64_t key   = 0;

    friend bool operator==(const ContextMediaMark&, const ContextMediaMark&) = default;
};
static_assert(sizeof(ContextMediaMark) == 16);

// Session digests (SlotState): FNV-1a 64 over the little-endian token id bytes, as 16 lowercase
// hex characters, the Qwen3.5 Program's digest of its token ledger.
[[nodiscard]] inline std::string session_digest(std::span<const TokenId> tokens) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const TokenId token : tokens) {
        const auto value = static_cast<std::uint32_t>(token);
        for (int shift = 0; shift < 32; shift += 8) {
            hash ^= static_cast<std::uint8_t>(value >> shift);
            hash *= 1099511628211ULL;
        }
    }
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(hash));
    return text;
}

// The checkpoint of a prompt's last messages: a later prompt that shares a long span with this
// one but goes on in other words (a document followed by another question, in the same message or
// the next) resumes there. Images copy a sequence's whole state, so a prompt gets at most one, and
// only past a long message: a chat of short turns resumes from its anchors and endpoints instead.
// With the last message (between the last two message boundaries at or below `end`, the request's
// anchor; the whole prompt without boundaries) at least kLong tokens, the checkpoint lies inside
// it, at the last multiple of kGrain kSlack tokens before its end, which a question of up to
// kSlack tokens after the shared span leaves shared. Otherwise, with the message before it that
// long, at the boundary between them. Moved to a media unit's start rather than inside one; none
// (0) within kSeparation of `frontiers` (the request's other image frontiers). The caller checks
// that an image there pays.
struct MessageCheckpoint {
    static constexpr std::uint32_t kGrain = 256, kSlack = 512, kLong = 768, kSeparation = 64;

    [[nodiscard]] static std::uint32_t at(std::span<const prefix_cache::TapHint> hints,
                                          std::uint32_t end,
                                          std::span<const std::uint32_t> frontiers,
                                          std::span<const ContextMediaMark> media) {
        std::vector<std::uint32_t> bounds{0};
        for (const prefix_cache::TapHint& hint : hints) {
            if (hint.kind == prefix_cache::TapHintKind::MessageBoundary && hint.position <= end) {
                bounds.push_back(hint.position);
            }
        }
        std::sort(bounds.begin(), bounds.end());
        bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());
        const std::size_t k     = bounds.size();
        const std::uint32_t top = k > 1 ? bounds[k - 1] : end;
        const std::uint32_t low = k > 1 ? bounds[k - 2] : 0;
        std::uint32_t frontier  = 0;
        if (top - low >= kLong) {
            frontier = (top - kSlack) / kGrain * kGrain;
        } else if (k > 2 && low - bounds[k - 3] >= kLong) {
            frontier = low;
        }
        for (const ContextMediaMark& mark : media) {
            if (frontier > mark.begin && frontier < mark.begin + mark.count) {
                frontier = mark.begin;
            }
        }
        if (frontier < kSeparation || frontier >= end) { return 0; }
        for (const std::uint32_t other : frontiers) {
            if (other + kSeparation > frontier && frontier + kSeparation > other) { return 0; }
        }
        return frontier;
    }

    // The checkpoint `at` moved down to the end of a prompt step, for an Engine whose prompt steps
    // each copy or read the experts the step routes to (experts off the GPU): a checkpoint
    // between two step ends would add a step, and a pass of the experts, to every prompt that
    // keeps one. Steps run from `from` (where the prompt resumes), end at each of `frontiers`
    // (sorted, the request's other kept states) and every `step` tokens after the last end. 0
    // when no step end other than a frontier lies above `from` and at or below `at`, or when that
    // end lies inside a media unit.
    [[nodiscard]] static std::uint32_t on_steps(std::uint32_t at,
                                                std::span<const std::uint32_t> frontiers,
                                                std::span<const ContextMediaMark> media,
                                                std::uint32_t step, std::uint32_t from = 0) {
        if (at <= from || step == 0) { return 0; }
        std::uint32_t position = from, last = 0;
        auto next = frontiers.begin();
        for (;;) {
            while (next != frontiers.end() && *next <= position) { ++next; }
            const std::uint32_t end =
                next != frontiers.end() ? std::min(position + step, *next) : position + step;
            if (end > at) { break; }
            last     = end;
            position = end;
        }
        if (last < from + kSeparation) { return 0; }
        for (const std::uint32_t other : frontiers) {
            if (other + kSeparation > last && last + kSeparation > other) { return 0; }
        }
        for (const ContextMediaMark& mark : media) {
            if (last > mark.begin && last < mark.begin + mark.count) { return 0; }
        }
        return last;
    }
};

// What an image's state was computed with beside its tokens and media (a family's LoRA scales):
// images of the same tokens and media with another identity hold other states. Zero for none.
using ContextImageIdentity = std::array<std::uint64_t, 2>;

// An image's LoRA identity (Snapshot::lora) crosses a record beside its position: its 16 bytes
// when the state ran with a nonzero scale, none when it did not. It is the image's identity in the
// store: images of one prompt at other scales hold other states.
template <class Header>
struct LoraImageHeader {
    static void write(const Header& header, std::vector<std::byte>& extra) {
        extra.clear();
        if (header.lora == std::array<std::uint64_t, 2>{}) { return; }
        extra.resize(sizeof(header.lora));
        std::memcpy(extra.data(), header.lora.data(), sizeof(header.lora));
    }

    static bool read(std::span<const std::byte> extra, Header& header) {
        header.lora = {};
        if (extra.empty()) { return true; }
        if (extra.size() != sizeof(header.lora)) { return false; }
        std::memcpy(header.lora.data(), extra.data(), sizeof(header.lora));
        return header.lora != std::array<std::uint64_t, 2>{};
    }

    static ContextImageIdentity identity(const Header& header) { return header.lora; }
};

// An image's header fields past `position` in a record: none by default. A codec may also give
// an image's identity (`static ContextImageIdentity identity(const Header&)`); without one, none.
struct PositionOnlyImageHeader {
    template <class Header>
    static void write(const Header&, std::vector<std::byte>&) {}

    template <class Header>
    static bool read(std::span<const std::byte> extra, Header&) {
        return extra.empty();
    }
};

enum class ImageAdmission { BestEffort, Required };

struct ContextImageStoreOptions {
    // Host pages the images may hold, rounded down to whole pages; zero disables the store.
    std::uint64_t host_budget = 0;
    // Of those, the pages pin_reserve() pins at startup, and that pin_behind()'s thread pins back
    // as images take them; the store pins the rest as images need them, and pin_ahead() while the
    // worker idles, up to the budget.
    std::uint64_t host_reserve = 0;
    // What shared GPU memory can still lock for the engine's devices (pinnable_host_memory_bytes),
    // read before each pin: the store pins only what leaves kPinnedRoomBytes of it for what the
    // process pins later. Without a function or a value, it pins until the host refuses.
    std::function<std::optional<std::uint64_t>()> pinnable;
    // The disk tier's directory for this profile; empty: none.
    std::filesystem::path disk_dir;
    std::uint64_t disk_budget = 0;
    // Prompts may resume from images only on disk (those a previous run left included); off
    // leaves the tier write-only.
    bool disk_restore = false;
    // The stable bytes at the start of an image at a position (see above), in which images of one
    // state share pages; without a function, each image has pages of its own.
    std::function<std::uint64_t(std::uint32_t)> stable_bytes;
};

// One record: this header, the profile, the family's fields, the tokens, the media units, the
// bytes.
struct ContextImageRecordHeader {
    char magic[8]               = {'N', 'I', 'N', 'F', 'I', 'M', 'G', '3'};
    std::uint32_t position      = 0;
    std::uint32_t path          = 0;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t media_units   = 0;
    std::uint32_t extra_bytes   = 0;
    std::uint32_t profile_bytes = 0;
    std::uint64_t bytes         = 0;
    // The image's first `shared_pages` pages are those of the file's record `shared_record`, and
    // the record leaves them out.
    std::uint32_t shared_record = 0;
    std::uint32_t shared_pages  = 0;
};
static_assert(sizeof(ContextImageRecordHeader) == 48);

// The prefix cache file: this header, the build identity it was written by, then `images`
// records, the hottest first.
struct ContextImageFileHeader {
    char magic[8]                = {'N', 'I', 'N', 'F', 'C', 'C', 'H', '3'};
    std::uint32_t images         = 0;
    std::uint32_t identity_bytes = 0;
};
static_assert(sizeof(ContextImageFileHeader) == 16);

// The store's options for a family's cache on `device`, which outlives the store: the disk tier,
// when --disk-kv-path names one, in the directory of `profile` beneath it, and the executor's
// `stable_bytes`, which are none without --host-cache-sharing.
[[nodiscard]] inline ContextImageStoreOptions
context_image_store_options(const ContextCacheOptions& cache, std::uint64_t host_budget,
                            std::uint64_t host_reserve, const std::string& profile,
                            const DeviceContext& device,
                            std::function<std::uint64_t(std::uint32_t)> stable_bytes) {
    ContextImageStoreOptions out;
    out.host_budget  = host_budget;
    out.host_reserve = host_reserve;
    out.stable_bytes = std::move(stable_bytes);
    out.pinnable     = [held = &device] { return pinnable_host_memory_bytes(*held); };
    if (!cache.disk_kv_path.empty()) {
        out.disk_dir     = cache.disk_kv_path / profile;
        out.disk_budget  = cache.disk_kv_capacity_bytes != 0 ? cache.disk_kv_capacity_bytes
                                                             : (std::uint64_t(64) << 30);
        out.disk_restore = cache.disk_kv_restore;
    }
    return out;
}

// A family's image profile: the family, its artifact, the KV storage and the image's size at
// positions 0 and 1 (which differ wherever the cache's rows, the rings or a drafter's state do),
// then `extra` (a drafter artifact, whatever else gives the state its meaning). `blocks`: images
// start with whole blocks (--host-cache-sharing).
template <class ArtifactId>
[[nodiscard]] std::string context_image_profile(std::string_view family, const ArtifactId& id,
                                                KvCacheStorage kv, std::uint64_t bytes_at_0,
                                                std::uint64_t bytes_at_1, std::string_view extra,
                                                bool blocks) {
    std::string out(family);
    out += blocks ? "-image3-blocks-" : "-image3-";
    for (const auto b : id) {
        char hex[3];
        std::snprintf(hex, sizeof(hex), "%02x", static_cast<unsigned>(b));
        out += hex;
    }
    out += "-kv" + std::to_string(static_cast<int>(kv)) + "-" + std::to_string(bytes_at_0) + "-" +
           std::to_string(bytes_at_1 - bytes_at_0);
    out += extra;
    return out;
}

template <class Header, class Codec = PositionOnlyImageHeader>
class ContextImageStore {
public:
    static constexpr std::size_t kPageBytes = std::size_t(8) << 20;

    // A pinned host page, which goes back to the free pages with the last image that holds it.
    using Page = std::shared_ptr<std::byte>;

    // A branch holds one vote per checkpoint it extends. Successive images on that branch
    // share the vote. The last image or live sequence releases it. Votes own no cache pages.
    struct Vote;
    struct Anchor {
        explicit Anchor(std::uint32_t at) : position(at) {}
        std::uint32_t position;
        std::vector<std::weak_ptr<Vote>> branches;
    };
    struct Vote {
        std::weak_ptr<Anchor> anchor;
        std::uint64_t used = 0;
    };
    using Votes = std::vector<std::shared_ptr<Vote>>;

    struct Lineage {
        std::vector<std::weak_ptr<std::byte>> pages;
        Votes votes;
    };

    // The codec's identity of an image's state (ContextImageIdentity), or none.
    [[nodiscard]] static ContextImageIdentity identity_of(const Header& header) {
        if constexpr (requires { Codec::identity(header); }) {
            return Codec::identity(header);
        } else {
            return {};
        }
    }

    ContextImageStore()                                    = default;
    ContextImageStore(const ContextImageStore&)            = delete;
    ContextImageStore& operator=(const ContextImageStore&) = delete;

    ~ContextImageStore() {
        if (!behind_) { return; }
        {
            std::lock_guard lock(behind_->mutex);
            behind_->stop = true;
        }
        behind_->changed.notify_all();
        behind_->thread.join();
    }

    struct Image {
        std::vector<TokenId> tokens;
        std::vector<ContextMediaMark> media;
        Header header{};
        PrefixReusePath path = PrefixReusePath::PrivateEndpoint;
        std::vector<Page> pages;    // empty while only on disk
        std::filesystem::path file; // empty unless on disk
        std::uint64_t bytes     = 0;
        std::uint64_t last_used = 0;
        std::uint64_t last_hit  = 0;
        std::uint32_t hits      = 0;
        std::shared_ptr<Anchor> anchor;
        Votes ancestors;
        // A retained conversation's snapshot: best-effort saves do not displace it.
        bool retained = false;
    };

    // `profile` names what an image's bytes mean; `image_bytes` is the executor's image size at a
    // position; `sync` waits for the copies the executor queued into or out of the pages, before
    // the host reads or writes them.
    void configure(const ContextImageStoreOptions& options, std::string profile,
                   std::function<std::uint64_t(std::uint32_t)> image_bytes,
                   std::function<void()> sync) {
        host_budget_  = options.host_budget / kPageBytes * kPageBytes;
        host_reserve_ = std::min(options.host_reserve / kPageBytes * kPageBytes, host_budget_);
        pinnable_     = options.pinnable;
        profile_      = std::move(profile);
        image_bytes_  = std::move(image_bytes);
        sync_         = std::move(sync);
        stable_bytes_ = options.stable_bytes;
        if (host_budget_ == 0 || options.disk_dir.empty()) { return; }
        disk_dir_     = options.disk_dir;
        disk_budget_  = options.disk_budget;
        disk_restore_ = options.disk_restore;
        std::filesystem::create_directories(disk_dir_);
        if (disk_restore_) { scan_disk(); }
    }

    [[nodiscard]] bool enabled() const noexcept { return host_budget_ != 0; }
    // A request admitted before a new image arrived can now have a longer match.
    // Looking up or evicting an image cannot improve that match.
    [[nodiscard]] std::uint64_t publication() const noexcept { return publication_; }

    // Only a prompt that has yet to compute its first token can wait for a peer.
    // Skip boundaries already restored at admission.
    [[nodiscard]] std::uint32_t next_frontier(std::span<const std::uint32_t> boundaries,
                                              std::uint32_t prefilled, std::uint32_t reused) const {
        if (!enabled() || prefilled != reused) { return 0; }
        const auto next = std::upper_bound(boundaries.begin(), boundaries.end(), prefilled);
        return next == boundaries.end() ? 0 : *next;
    }

    [[nodiscard]] std::uint64_t host_budget() const noexcept { return host_budget_; }
    [[nodiscard]] std::uint64_t host_used() const noexcept { return host_used_; }
    // The pinned pages: those the images hold and the free ones.
    [[nodiscard]] std::uint64_t host_pinned() const noexcept {
        return std::uint64_t(free_pages_.size()) * kPageBytes + host_used_;
    }
    [[nodiscard]] std::uint64_t disk_used() const noexcept { return disk_used_; }
    [[nodiscard]] const std::string& profile() const noexcept { return profile_; }
    [[nodiscard]] const std::vector<Image>& images() const noexcept { return images_; }

    [[nodiscard]] static std::uint64_t page_rounded(std::uint64_t bytes) noexcept {
        return (bytes + kPageBytes - 1) / kPageBytes * kPageBytes;
    }

    // Pins the reserve now, in parts of up to kReservePartPages pages (pin_within_room: Windows
    // and WSL2 charge page-locked memory to every GPU's shared memory segment, about half of
    // Windows' memory), and keeps of the budget past the reserve only what shared GPU memory has
    // room for. Returns the budget's bytes that went: 0 when the reserve pinned whole and the rest
    // has room.
    std::uint64_t pin_reserve() {
        const std::uint64_t asked = host_budget_;
        while (host_reserve_ > host_pinned()) {
            const auto count = static_cast<std::size_t>(std::min<std::uint64_t>(
                kReservePartPages, (host_reserve_ - host_pinned()) / kPageBytes));
            if (!pin_within_room(count)) { break; }
        }
        const auto rest = static_cast<std::size_t>((host_budget_ - host_pinned()) / kPageBytes);
        if (const std::size_t room = pinnable_pages(rest); room < rest) {
            host_budget_ = host_pinned() + room * kPageBytes;
        }
        return asked - host_budget_;
    }

    // Whether the idle worker pins another chunk: the pinned pages hold less than the budget, so
    // an image stored later takes pinned pages instead of pinning its own while its request
    // waits. A pin that fails or finds no room ends idle pinning (pin_within_room).
    [[nodiscard]] bool pins_ahead() const noexcept { return pages_ahead() != 0; }

    void pin_ahead() {
        drain_behind();
        (void)pin_within_room(pages_ahead());
    }

    // Pins pages back to the reserve as images take them, on a thread of the store's own, one
    // 8 MiB page at a time (`bind` makes the engine's device current there), so that an image
    // stored while requests run takes pinned pages instead of pinning its own while its request
    // waits. Registering a page holds the driver's lock for about 1 ms; faulting in the next page
    // between two registrations (about 5 ms on one thread) lets the engine's launches through,
    // where back-to-back registrations held them for up to 47 ms (RTX 3090). A refused page ends
    // pinning as pin_within_room does.
    void pin_behind(std::function<void()> bind) {
        if (behind_ || pinning_stopped_ || host_reserve_ == 0) { return; }
        behind_        = std::make_unique<Behind>();
        Behind& behind = *behind_;
        behind.thread  = std::thread([&behind, bind = std::move(bind)] { run_behind(behind, bind); });
        refill_behind();
    }

    // Raise the free-page target without making the engine wait for the extra pages.
    void grow_reserve(std::uint64_t bytes) {
        if (!behind_ || pinning_stopped_) { return; }
        const auto target = std::min(bytes / kPageBytes * kPageBytes, host_budget_);
        if (target <= host_reserve_) { return; }
        host_reserve_ = target;
        refill_behind();
    }

    // Waits for the pages asked of pin_behind()'s thread and takes them.
    void settle_pins() {
        if (!behind_) { return; }
        {
            std::unique_lock lock(behind_->mutex);
            behind_->changed.wait(lock, [&] { return behind_->wanted == 0 && !behind_->busy; });
        }
        adopt_behind();
    }

    // The image of exactly these tokens and media.
    [[nodiscard]] std::optional<std::size_t>
    index(std::span<const TokenId> tokens, std::span<const ContextMediaMark> media,
          const ContextImageIdentity& identity = {}) const {
        for (std::size_t i = 0; i < images_.size(); ++i) {
            if (std::ranges::equal(images_[i].tokens, tokens) &&
                std::ranges::equal(images_[i].media, media) &&
                identity_of(images_[i].header) == identity) {
                return i;
            }
        }
        return std::nullopt;
    }

    // The image that serves the most, by `length(image)`, of those a prompt may resume from: in
    // host pages, or on disk when the disk tier restores. {index, 0} when none serves.
    template <class Length>
    [[nodiscard]] std::pair<std::size_t, std::uint32_t> best(Length&& length) const {
        std::pair<std::size_t, std::uint32_t> out{0, 0};
        for (std::size_t i = 0; i < images_.size(); ++i) {
            if (images_[i].pages.empty() && !disk_restore_) { continue; }
            const std::uint32_t served = length(images_[i]);
            if (served > out.second) { out = {i, served}; }
        }
        return out;
    }

    // Marks an existing image as a retained conversation snapshot, or clears the mark.
    bool set_retained(std::span<const TokenId> tokens, std::span<const ContextMediaMark> media,
                      bool retained, const ContextImageIdentity& identity = {}) {
        const auto at = index(tokens, media, identity);
        if (!at) { return false; }
        images_[*at].retained = retained;
        return true;
    }

    // Keep an already selected source through the outgoing slot's best-effort saves.
    // The guard follows the image across vector moves. It owns no KV pages.
    [[nodiscard]] std::shared_ptr<const Anchor> protect(std::size_t i) {
        Image& image = images_.at(i);
        if (!image.anchor) { image.anchor = std::make_shared<Anchor>(image.header.position); }
        return image.anchor;
    }

    // Leaves a sequence the pages its state still holds after it moved back to `position` and
    // wrote on from there.
    void trim(Lineage& lineage, std::uint32_t position) const {
        lineage.pages.resize(std::min(lineage.pages.size(), stable_pages(position)));
        std::erase_if(lineage.votes, [position](const auto& vote) {
            const auto at = vote->anchor.lock();
            return !at || at->position > position;
        });
    }

    // Keeps an image of the state at `position` of the sequence of `lineage`, unless the store
    // holds that prefix already or cannot make room. `save(pages, page_bytes, first)` copies the
    // image into its pages from page `first` on (those before it hold their bytes already) and
    // returns its header. Returns the bytes copied, or nothing.
    template <class Save>
    std::optional<std::uint64_t> put(std::vector<TokenId> tokens,
                                     std::vector<ContextMediaMark> media, PrefixReusePath path,
                                     std::uint32_t position, Lineage& lineage, Save&& save,
                                     ImageAdmission admission = ImageAdmission::BestEffort,
                                     const ContextImageIdentity& identity = {}) {
        if (!enabled()) { return std::nullopt; }
        if (const auto known = index(tokens, media, identity)) {
            images_[*known].last_used = ++clock_;
            return std::nullopt;
        }
        const std::uint64_t bytes = image_bytes_(position);
        if (page_rounded(bytes) > host_budget_) { return std::nullopt; }
        // Held from here on, so making room leaves them.
        const std::size_t stable = stable_pages(position);
        std::vector<Page> held;
        for (const auto& page : lineage.pages) {
            if (held.size() == stable) { break; }
            Page locked = page.lock();
            if (!locked) { break; }
            held.push_back(std::move(locked));
        }
        const std::size_t first          = held.size();
        const std::uint64_t shared_bytes = std::uint64_t(first) * kPageBytes;
        ++demand_;
        if (!make_room(page_rounded(bytes) - shared_bytes, admission)) { return std::nullopt; }
        Image image;
        image.tokens = std::move(tokens);
        image.media  = std::move(media);
        image.path   = path;
        image.bytes  = bytes;
        image.pages  = take_pages(bytes, std::move(held));
        if (image.pages.empty()) { return std::nullopt; }
        const auto pages = addresses(image);
        image.header     = save(std::span<std::byte* const>(pages), kPageBytes, first);
        if (stable > first) { follow(lineage, image, stable); }
        image.anchor = std::make_shared<Anchor>(position);
        for (const auto& vote : lineage.votes) {
            if (auto at = vote->anchor.lock(); at && at->position < position) {
                vote->used = demand_;
                image.ancestors.push_back(vote);
            }
        }
        lineage.votes.push_back(branch(image.anchor));
        image.last_used = ++clock_;
        images_.push_back(std::move(image));
        ++publication_;
        return bytes - shared_bytes;
    }

    // Copies the image of `tokens` and `media` back through `load(header, pages, page_bytes)`,
    // reading it from its file first when it is only on disk; the sequence of `lineage`, which it
    // is loaded into, holds its stable pages then. Returns its bytes, or nothing when the store no
    // longer holds it.
    template <class Load>
    std::optional<std::uint64_t> load(std::span<const TokenId> tokens,
                                      std::span<const ContextMediaMark> media, Lineage& lineage,
                                      Load&& load, const ContextImageIdentity& identity = {}) {
        auto at = index(tokens, media, identity);
        if (!at) { return std::nullopt; }
        if (images_[*at].pages.empty()) {
            const auto guard = protect(*at);
            if (!make_room(page_rounded(images_[*at].bytes)) ||
                !(at = index(tokens, media, identity))) {
                return std::nullopt;
            }
            if (!read_file(images_[*at])) { return std::nullopt; }
        }
        Image& image     = images_[*at];
        const auto pages = addresses(image);
        lineage = {};
        load(static_cast<const Header&>(image.header), std::span<std::byte* const>(pages),
             kPageBytes);
        ++demand_;
        follow(lineage, image, stable_pages(image.header.position));
        if (!image.anchor) { image.anchor = std::make_shared<Anchor>(image.header.position); }
        for (const auto& vote : image.ancestors) {
            if (auto at = vote->anchor.lock()) {
                lineage.votes.push_back(branch(at));
            }
        }
        lineage.votes.push_back(branch(image.anchor));
        image.hits      = std::min(16U, heat(image) + 1U);
        image.last_hit  = demand_;
        image.last_used = ++clock_;
        return image.bytes;
    }

    // Drops the images `drop(image)` names, their files too.
    template <class Drop>
    void drop_if(Drop&& drop) {
        for (std::size_t i = images_.size(); i-- > 0;) {
            Image& image = images_[i];
            if (!drop(static_cast<const Image&>(image))) { continue; }
            remove_file(image);
            give_back(image);
            images_.erase(images_.begin() + static_cast<std::ptrdiff_t>(i));
        }
    }

    [[nodiscard]] bool has_disk_tier() const noexcept { return !disk_dir_.empty(); }

    // A clean stop: the images held only in host pages go to the disk tier, the least recently used
    // first, so that the tier's budget keeps the most recent. A file holds its whole image, so of
    // images that share pages only the highest priority go, as many as the host budget would hold apart.
    // Returns how many and their bytes.
    std::pair<std::uint32_t, std::uint64_t> spill_to_disk() {
        if (disk_dir_.empty()) { return {0, 0}; }
        std::vector<std::size_t> order;
        for (std::size_t i = 0; i < images_.size(); ++i) {
            if (!images_[i].pages.empty() && images_[i].file.empty()) { order.push_back(i); }
        }
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return colder(images_[b], images_[a]);
        });
        std::uint64_t apart = 0;
        const auto past     = std::ranges::find_if(order, [&](std::size_t i) {
            apart += page_rounded(images_[i].bytes);
            return apart > host_budget_;
        });
        order.erase(past, order.end());
        std::ranges::reverse(order);
        std::uint32_t written = 0;
        std::uint64_t bytes   = 0;
        for (const std::size_t i : order) {
            write_file(images_[i]);
            if (!images_[i].file.empty()) {
                ++written;
                bytes += record_bytes(images_[i]);
            }
        }
        return {written, bytes};
    }

    // ---- Records: session slot files and the prefix cache file ---------------------------------

    // The image of `tokens` and `media` as one record (a session slot's file), its bytes in the
    // host pages that hold them. The pages stay the record's until it is gone; a later make_room
    // or take_pages on the worker takes them back (collect_lent), so the record may go on any
    // thread.
    SnapshotBytes record(std::span<const TokenId> tokens, std::span<const ContextMediaMark> media,
                         const ContextImageIdentity& identity = {}) {
        auto at = index(tokens, media, identity);
        if (!at) { throw std::invalid_argument("the host cache cannot hold the session"); }
        const auto guard = protect(*at);
        if (images_[*at].pages.empty() &&
            (!make_room(page_rounded(images_[*at].bytes)) ||
             !(at = index(tokens, media, identity)) ||
             !read_file(images_[*at]))) {
            throw std::invalid_argument("the session's image file is unreadable");
        }
        if (sync_) { sync_(); }
        const Image& image = images_[*at];
        std::vector<std::byte> extra;
        const ContextImageRecordHeader head = record_head(image, extra);
        std::vector<std::uint8_t> fields;
        fields.reserve(static_cast<std::size_t>(record_bytes(image) - image.bytes));
        const auto put = [&](const void* data, std::size_t bytes) {
            const auto* begin = static_cast<const std::uint8_t*>(data);
            fields.insert(fields.end(), begin, begin + bytes);
        };
        put(&head, sizeof(head));
        put(profile_.data(), profile_.size());
        put(extra.data(), extra.size());
        put(image.tokens.data(), 4 * image.tokens.size());
        put(image.media.data(), sizeof(ContextMediaMark) * image.media.size());
        SnapshotBytes out;
        out.append(std::move(fields));
        const auto& held =
            lent_.emplace_back(std::make_shared<const std::vector<Page>>(image.pages));
        for (std::uint64_t at_byte = 0; at_byte < image.bytes; at_byte += kPageBytes) {
            const std::byte* page = (*held)[at_byte / kPageBytes].get();
            out.append({held, reinterpret_cast<const std::uint8_t*>(page)},
                       static_cast<std::size_t>(
                           std::min<std::uint64_t>(kPageBytes, image.bytes - at_byte)));
        }
        return out;
    }

    // Adopts the records of a session slot's file into host pages, each the most recently used
    // image as it comes, replacing an image of the same prefix; returns the last one's index. A
    // record of another profile, or not a record, throws std::invalid_argument.
    std::size_t adopt(std::span<const std::uint8_t> records) {
        RecordView view(records);
        std::istream in(&view);
        const auto fill = [&](Image& image) {
            const std::span<const std::uint8_t> bytes = view.take(image.bytes);
            if (bytes.size() != image.bytes) { return false; }
            for_each_block(image.pages.size(), host_copy_threads(bytes.size()), [&](std::size_t k) {
                const std::size_t at = k * kPageBytes;
                std::memcpy(image.pages[k].get(), bytes.data() + at,
                            std::min(kPageBytes, bytes.size() - at));
            });
            return true;
        };
        std::size_t last = 0;
        do { last = adopt_record(in, fill); } while (view.left() != 0);
        return last;
    }

    // Writes every image, the hottest first, to the prefix cache file for builds of
    // `identity`; returns how many, or nothing when the save failed or `control` abandoned it,
    // which leaves the previous file.
    std::optional<std::uint32_t> save_file(const std::filesystem::path& file,
                                           std::string_view identity,
                                           const PrefixCacheSaveControl& control) {
        if (!control.begin()) { return std::nullopt; }
        const auto temporary = std::filesystem::path(file).concat(".tmp");
        std::vector<std::size_t> order(images_.size());
        for (std::size_t i = 0; i < order.size(); ++i) { order[i] = i; }
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return colder(images_[b], images_[a]);
        });
        if (sync_) { sync_(); }
        ContextImageFileHeader head;
        head.identity_bytes = static_cast<std::uint32_t>(identity.size());
        bool saved          = false;
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(&head), sizeof(head));
            out.write(identity.data(), std::streamsize(identity.size()));
            std::vector<const Image*> records; // those in host pages, null for a copied file
            for (const std::size_t i : order) {
                if (control.abandoned()) { break; }
                Image& image = images_[i];
                if (image.pages.empty()) {
                    // Copied from its disk file as it lies.
                    std::ifstream in(image.file, std::ios::binary);
                    if (!in) { continue; }
                    out << in.rdbuf();
                    records.push_back(nullptr);
                } else {
                    // The earlier record with the most of its leading pages.
                    std::uint32_t record = 0, shared = 0;
                    for (std::size_t k = 0; k < records.size(); ++k) {
                        if (records[k] == nullptr) { continue; }
                        const auto run = std::ranges::mismatch(image.pages, records[k]->pages);
                        const auto n   = static_cast<std::uint32_t>(run.in1 - image.pages.begin());
                        if (n > shared) {
                            record = static_cast<std::uint32_t>(k);
                            shared = n;
                        }
                    }
                    write_record(out, image, record, shared);
                    records.push_back(&image);
                }
                ++head.images;
            }
            out.seekp(0);
            out.write(reinterpret_cast<const char*>(&head), sizeof(head));
            saved = static_cast<bool>(out) && !control.abandoned();
        }
        std::error_code failed;
        if (saved) { std::filesystem::rename(temporary, file, failed); }
        if (!saved || failed) {
            std::filesystem::remove(temporary, failed);
            control.end(false);
            return std::nullopt;
        }
        control.end(true);
        return head.images;
    }

    // Read the highest-priority images first, including those the disk scan found.
    // A different build or profile, or a missing file, ends the read. Return the number kept.
    std::uint32_t load_file(const std::filesystem::path& file, std::string_view identity) {
        std::ifstream in(file, std::ios::binary);
        ContextImageFileHeader head;
        if (!in || !in.read(reinterpret_cast<char*>(&head), sizeof(head)) ||
            std::memcmp(head.magic, ContextImageFileHeader{}.magic, 8) != 0 ||
            head.identity_bytes != identity.size()) {
            return 0;
        }
        std::string written(head.identity_bytes, '\0');
        if (!in.read(written.data(), std::streamsize(written.size())) || written != identity) {
            return 0;
        }
        std::uint32_t kept = 0;
        std::vector<std::vector<Page>> records; // the pages of each record kept, for later ones
        for (std::uint32_t n = 0; n < head.images; ++n) {
            Image image;
            ContextImageRecordHeader record;
            if (!read_record_head(in, image, record)) { break; }
            records.emplace_back();
            const std::uint64_t shared_bytes = std::uint64_t(record.shared_pages) * kPageBytes;
            std::vector<Page> held;
            if (record.shared_pages != 0 && record.shared_record < n &&
                records[record.shared_record].size() >= record.shared_pages) {
                const auto& pages = records[record.shared_record];
                held.assign(pages.begin(), pages.begin() + std::ptrdiff_t(record.shared_pages));
            }
            const std::uint64_t rounded = page_rounded(image.bytes) - shared_bytes;
            const auto known = index(image.tokens, image.media, identity_of(image.header));
            if ((known && !images_[*known].pages.empty()) || held.size() != record.shared_pages ||
                host_used_ + rounded > host_budget_) {
                in.seekg(std::streamoff(image.bytes - shared_bytes), std::ios::cur);
                continue;
            }
            // An image the scan found on disk keeps its file and gets its bytes from this one.
            Image& into = known ? images_[*known] : image;
            into.pages  = take_pages(into.bytes, std::move(held));
            if (into.pages.empty()) { break; }
            if (!read_bytes(in, into, record.shared_pages)) {
                give_back(into);
                break;
            }
            records.back() = into.pages;
            into.last_used = head.images - n; // the file's order of use
            if (!known) { images_.push_back(std::move(image)); }
            ++kept;
        }
        clock_ = std::max<std::uint64_t>(clock_, head.images);
        return kept;
    }

private:
    static constexpr std::size_t kPinAheadPages = 8;
    // 1 GiB.
    static constexpr std::size_t kReservePartPages = 128;
    // Of what shared GPU memory can still lock, what the store's pins leave for the process's
    // later ones; also what a refused pin gives back at least.
    static constexpr std::uint64_t kPinnedRoomBytes = std::uint64_t(kReservePartPages) * kPageBytes;

    // The pages pin_ahead() pins: a chunk, or what is left of the budget.
    [[nodiscard]] std::size_t pages_ahead() const noexcept {
        const std::uint64_t pinned = host_pinned();
        if (pinning_stopped_ || pinned >= host_budget_) { return 0; }
        return static_cast<std::size_t>(
            std::min<std::uint64_t>(kPinAheadPages, (host_budget_ - pinned) / kPageBytes));
    }

    // Of `count` more pages, those the store may pin now: all of them, or those that leave
    // kPinnedRoomBytes of what shared GPU memory can still lock where the platform reports it.
    [[nodiscard]] std::size_t pinnable_pages(std::size_t count) const {
        const std::optional<std::uint64_t> room = pinnable_ ? pinnable_() : std::nullopt;
        if (!room) { return count; }
        const std::uint64_t spare = *room > kPinnedRoomBytes ? *room - kPinnedRoomBytes : 0;
        return static_cast<std::size_t>(std::min<std::uint64_t>(count, spare / kPageBytes));
    }

    // Pins `count` more free pages, or those pinnable_pages allows. When fewer pin, the budget
    // shrinks to the pages pinned, which the images then share, and the store pins no more ahead
    // of need. When the host refused them, pinned chunks no image holds a page of go back first,
    // the most recent first, until at least kReservePartPages pages went back or none is left, so
    // what the process pins later finds memory the host still locks. Returns whether all pinned.
    bool pin_within_room(std::size_t count) {
        const std::size_t allowed = pinnable_pages(count);
        bool refused              = false;
        try {
            pin_pages(allowed);
        } catch (const std::exception&) { refused = true; }
        if (!refused && allowed == count) { return true; }
        if (refused) { give_back_free_chunks(); }
        stop_pinning();
        return false;
    }

    void give_back_free_chunks() {
        std::vector<std::uintptr_t> free(free_pages_.size());
        std::ranges::transform(free_pages_, free.begin(), [](const std::byte* page) {
            return reinterpret_cast<std::uintptr_t>(page);
        });
        std::ranges::sort(free);
        std::size_t returned = 0;
        for (std::size_t c = chunks_.size(); c-- > 0 && returned < kReservePartPages;) {
            const auto begin = reinterpret_cast<std::uintptr_t>(chunks_[c]->data());
            const auto end   = begin + chunks_[c]->size();
            const std::size_t pages = chunks_[c]->size() / kPageBytes;
            const auto first = std::ranges::lower_bound(free, begin);
            if (std::size_t(std::lower_bound(first, free.end(), end) - first) != pages) {
                continue;
            }
            std::erase_if(free_pages_, [&](const std::byte* page) {
                const auto at = reinterpret_cast<std::uintptr_t>(page);
                return at >= begin && at < end;
            });
            chunks_.erase(chunks_.begin() + std::ptrdiff_t(c));
            returned += pages;
        }
    }

    // Pins `count` more free pages in one allocation.
    void pin_pages(std::size_t count) {
        if (count == 0) { return; }
        auto chunk = std::make_unique<HostPages>(count * kPageBytes);
        chunk->pin();
        add_chunk(std::move(chunk));
    }

    // Makes a pinned chunk's pages free pages.
    void add_chunk(std::unique_ptr<HostPages> chunk) {
        const std::size_t count = chunk->size() / kPageBytes;
        // Room for every page, so that one an image gives back never allocates.
        free_pages_.reserve(static_cast<std::size_t>(host_pinned() / kPageBytes) + count);
        auto* base = static_cast<std::byte*>(chunk->data());
        for (std::size_t i = count; i-- > 0;) { free_pages_.push_back(base + i * kPageBytes); }
        chunks_.push_back(std::move(chunk));
    }

    // pin_behind()'s thread and what it shares with the worker. Its pages count against the
    // budget from when they are asked for; the worker takes them (adopt_behind) before it pins
    // or takes pages itself.
    struct Behind {
        std::mutex mutex;
        std::condition_variable changed;
        std::size_t wanted = 0; // pages asked for and not begun
        bool busy          = false;
        bool refused       = false;
        bool stop          = false;
        std::vector<std::unique_ptr<HostPages>> ready; // pinned, not yet the store's
        std::thread thread;
    };

    static void run_behind(Behind& behind, const std::function<void()>& bind) {
        bool bound = true;
        try {
            if (bind) { bind(); }
        } catch (const std::exception&) { bound = false; }
        std::unique_lock lock(behind.mutex);
        for (;;) {
            behind.changed.wait(lock, [&] { return behind.stop || behind.wanted != 0; });
            if (behind.stop) { return; }
            std::unique_ptr<HostPages> page;
            if (bound) {
                --behind.wanted;
                behind.busy = true;
                lock.unlock();
                try {
                    page = std::make_unique<HostPages>(kPageBytes);
                    page->pin();
                } catch (const std::exception&) { page.reset(); }
                lock.lock();
                behind.busy = false;
            }
            if (page) {
                behind.ready.push_back(std::move(page));
            } else {
                behind.refused = true;
                behind.wanted  = 0;
            }
            behind.changed.notify_all();
        }
    }

    // Takes the pages pin_behind()'s thread pinned; after a refusal, ends pinning as
    // pin_within_room does.
    void adopt_behind() {
        if (!behind_) { return; }
        std::vector<std::unique_ptr<HostPages>> ready;
        bool refused = false;
        {
            std::lock_guard lock(behind_->mutex);
            ready.swap(behind_->ready);
            refused = std::exchange(behind_->refused, false);
        }
        for (auto& page : ready) { add_chunk(std::move(page)); }
        if (refused) {
            give_back_free_chunks();
            stop_pinning();
        }
    }

    // Asks pin_behind()'s thread for no more pages and takes those it pinned, waiting for the one
    // in progress.
    void drain_behind() {
        if (!behind_) { return; }
        {
            std::unique_lock lock(behind_->mutex);
            behind_->wanted = 0;
            behind_->changed.wait(lock, [&] { return !behind_->busy; });
        }
        adopt_behind();
    }

    // Asks pin_behind()'s thread for the pages that bring the free ones back to the reserve,
    // within the budget and what pinnable_pages allows; with less room than that, the budget
    // shrinks as in pin_within_room.
    void refill_behind() {
        if (!behind_ || pinning_stopped_) { return; }
        std::lock_guard lock(behind_->mutex);
        const std::size_t asked =
            behind_->wanted + (behind_->busy ? 1U : 0U) + behind_->ready.size();
        const std::size_t free    = free_pages_.size() + asked;
        const std::size_t pinned  = static_cast<std::size_t>(host_pinned() / kPageBytes) + asked;
        const auto reserve        = static_cast<std::size_t>(host_reserve_ / kPageBytes);
        const auto budget         = static_cast<std::size_t>(host_budget_ / kPageBytes);
        if (free >= reserve || pinned >= budget) { return; }
        const std::size_t count   = std::min(reserve - free, budget - pinned);
        const std::size_t allowed = pinnable_pages(count);
        if (allowed < count) {
            host_budget_     = std::uint64_t(pinned + allowed) * kPageBytes;
            host_reserve_    = std::min(host_reserve_, host_budget_);
            pinning_stopped_ = true;
        }
        if (allowed == 0) { return; }
        behind_->wanted += allowed;
        behind_->changed.notify_all();
    }

    void stop_pinning() {
        host_budget_     = std::min(host_budget_, host_pinned());
        host_reserve_    = std::min(host_reserve_, host_budget_);
        pinning_stopped_ = true;
    }

    // Pages for an image of `bytes` after the shared ones in `pages`, pinning more when the free
    // ones fall short; the caller has made room for them (make_room), so the pages stay within the
    // budget. Empty when more pages cannot be pinned (pin_within_room).
    std::vector<Page> take_pages(std::uint64_t bytes, std::vector<Page> pages = {}) {
        const auto count       = static_cast<std::size_t>(page_rounded(bytes) / kPageBytes);
        const std::size_t more = count - pages.size();
        collect_lent();
        adopt_behind();
        if (free_pages_.size() < more) { drain_behind(); }
        if (free_pages_.size() < more && !pin_within_room(more - free_pages_.size())) {
            return {};
        }
        pages.reserve(count);
        while (pages.size() < count) {
            std::byte* page = free_pages_.back();
            free_pages_.pop_back();
            host_used_ += kPageBytes;
            pages.emplace_back(page, [this](std::byte* returned) {
                host_used_ -= kPageBytes;
                free_pages_.push_back(returned);
            });
        }
        refill_behind();
        return pages;
    }

    static void give_back(Image& image) { image.pages.clear(); }

    [[nodiscard]] static std::vector<std::byte*> addresses(const Image& image) {
        std::vector<std::byte*> out(image.pages.size());
        std::ranges::transform(image.pages, out.begin(),
                               [](const Page& page) { return page.get(); });
        return out;
    }

    // One record of `in` into host pages as the most recently used image, replacing an image of
    // the same prefix; `fill(image)` puts the record's bytes into its pages, false when they are
    // not all there. Returns the image's index. A record of another profile, or not a record,
    // throws std::invalid_argument.
    template <class Fill>
    std::size_t adopt_record(std::istream& in, Fill&& fill) {
        Image image;
        ContextImageRecordHeader head;
        if (!read_record_head(in, image, head) || head.shared_pages != 0) {
            throw std::invalid_argument(
                "session snapshot file was not written for this model and configuration");
        }
        drop_if([&](const Image& held) {
            return held.tokens == image.tokens && held.media == image.media;
        });
        if (!make_room(page_rounded(image.bytes))) {
            throw std::invalid_argument("session snapshot does not fit the host cache budget");
        }
        image.pages = take_pages(image.bytes);
        if (image.pages.empty()) {
            throw std::runtime_error("context image: cannot pin host pages for the session");
        }
        if (sync_) { sync_(); }
        if (!fill(image)) {
            give_back(image);
            throw std::invalid_argument("session snapshot file is truncated");
        }
        image.last_used = ++clock_;
        images_.push_back(std::move(image));
        ++publication_;
        return images_.size() - 1;
    }

    // Records in memory, read as a stream up to each one's bytes, which are taken as they lie.
    class RecordView : public std::streambuf {
    public:
        explicit RecordView(std::span<const std::uint8_t> bytes) {
            auto* begin = reinterpret_cast<char*>(const_cast<std::uint8_t*>(bytes.data()));
            setg(begin, begin, begin + bytes.size());
        }

        [[nodiscard]] std::size_t left() const noexcept {
            return static_cast<std::size_t>(egptr() - gptr());
        }

        // The next `bytes`, or what is left of them.
        std::span<const std::uint8_t> take(std::uint64_t bytes) noexcept {
            const std::size_t count = std::min<std::uint64_t>(bytes, left());
            char* const at          = gptr();
            setg(eback(), at + count, egptr());
            return {reinterpret_cast<const std::uint8_t*>(at), count};
        }
    };

    // Takes back the pages of records that are gone (record()).
    void collect_lent() {
        std::erase_if(lent_, [](const auto& held) {
            if (held.use_count() != 1) { return false; }
            // After the last reader of the pages, whose release of the record the count shows.
            std::atomic_thread_fence(std::memory_order_acquire);
            return true;
        });
    }

    // The whole pages of an image's stable bytes at `position`.
    [[nodiscard]] std::size_t stable_pages(std::uint32_t position) const {
        return stable_bytes_ ? static_cast<std::size_t>(stable_bytes_(position) / kPageBytes) : 0;
    }

    static void follow(Lineage& lineage, const Image& image, std::size_t stable) {
        lineage.pages.assign(image.pages.begin(), image.pages.begin() + std::ptrdiff_t(stable));
    }

    std::shared_ptr<Vote> branch(const std::shared_ptr<Anchor>& at) const {
        std::erase_if(at->branches, [](const auto& weak) { return weak.expired(); });
        auto vote = std::make_shared<Vote>(Vote{at, demand_});
        at->branches.emplace_back(vote);
        return vote;
    }

    // Age by cache demand, not by idle time. An unrelated miss puts pressure on
    // every old branch once, not once per candidate examined during the lookup.
    [[nodiscard]] std::uint64_t age(const Image& image, std::uint64_t used) const {
        const auto window = std::max<std::uint64_t>(8, host_budget_ / page_rounded(image.bytes));
        return (demand_ - used) / window;
    }

    // Count successful restores, never lookups or duplicate writes. Like the hybrid index,
    // age the hits in cache turnovers. Rejected writes advance demand too, so a burst cannot
    // lock out the next working set. Private endpoints can themselves become useful prefixes.
    [[nodiscard]] std::uint32_t heat(const Image& image) const {
        if (image.hits == 0) { return 0; }
        const auto elapsed = age(image, image.last_hit);
        return elapsed < 5 ? image.hits >> elapsed : 0U;
    }

    // One writer alone is not evidence of reuse. Count extra branches before recent hits.
    [[nodiscard]] std::size_t forks(const Image& image) const {
        if (!image.anchor) { return 0; }
        std::size_t active = 0;
        for (const auto& weak : image.anchor->branches) {
            if (const auto vote = weak.lock(); vote && age(image, vote->used) == 0) { ++active; }
        }
        return active > 1 ? active - 1 : 0;
    }

    [[nodiscard]] bool colder(const Image& a, const Image& b) const {
        const auto left = forks(a), right = forks(b);
        if (left != right) { return left < right; }
        const auto x = heat(a), y = heat(b);
        return x != y ? x < y : a.last_used < b.last_used;
    }

    // Before admitting a speculative save, ensure cold victims alone suffice. Count a page
    // only when the last owner would release it, including pages held by the incoming branch.
    // A restore already has a reader and may displace a hot image when necessary.
    bool make_room(std::uint64_t bytes, ImageAdmission admission = ImageAdmission::Required) {
        if (bytes > host_budget_) { return false; }
        collect_lent();
        if (host_used_ + bytes <= host_budget_) { return true; }
        std::vector<std::size_t> order;
        for (std::size_t i = 0; i < images_.size(); ++i) {
            const auto& image = images_[i];
            if (image.pages.empty() || image.anchor.use_count() > 1) { continue; }
            if (admission == ImageAdmission::BestEffort &&
                (image.retained || forks(image) || heat(image))) {
                continue;
            }
            order.push_back(i);
        }
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            if (images_[a].retained != images_[b].retained) {
                return !images_[a].retained;
            }
            return colder(images_[a], images_[b]);
        });
        std::unordered_map<const std::byte*, long> owners;
        std::uint64_t available = host_budget_ - host_used_;
        std::size_t count = 0;
        while (available < bytes) {
            if (count == order.size()) { return false; }
            for (const Page& page : images_[order[count++]].pages) {
                if (page.use_count() == 1 || ++owners[page.get()] == page.use_count()) {
                    available += kPageBytes;
                }
            }
        }
        for (std::size_t i = 0; i < count; ++i) {
            Image& victim = images_[order[i]];
            write_file(victim);
            give_back(victim);
        }
        drop_dead();
        return true;
    }

    void drop_dead() {
        std::erase_if(images_,
                      [](const Image& image) { return image.pages.empty() && image.file.empty(); });
    }

    [[nodiscard]] std::uint64_t record_bytes(const Image& image) const {
        std::vector<std::byte> extra;
        Codec::write(image.header, extra);
        return sizeof(ContextImageRecordHeader) + profile_.size() + extra.size() +
               4 * image.tokens.size() + sizeof(ContextMediaMark) * image.media.size() +
               image.bytes;
    }

    // A whole record's header, and the family's fields into `extra`.
    ContextImageRecordHeader record_head(const Image& image, std::vector<std::byte>& extra) const {
        Codec::write(image.header, extra);
        ContextImageRecordHeader head;
        head.position      = image.header.position;
        head.path          = static_cast<std::uint32_t>(image.path);
        head.prompt_tokens = static_cast<std::uint32_t>(image.tokens.size());
        head.media_units   = static_cast<std::uint32_t>(image.media.size());
        head.extra_bytes   = static_cast<std::uint32_t>(extra.size());
        head.profile_bytes = static_cast<std::uint32_t>(profile_.size());
        head.bytes         = image.bytes;
        return head;
    }

    // One record of an image in host pages, whose copies have completed, without the first
    // `shared` pages, which the file's record `record` holds.
    void write_record(std::ostream& out, const Image& image, std::uint32_t record = 0,
                      std::uint32_t shared = 0) const {
        std::vector<std::byte> extra;
        ContextImageRecordHeader head = record_head(image, extra);
        head.shared_record            = record;
        head.shared_pages             = shared;
        out.write(reinterpret_cast<const char*>(&head), sizeof(head));
        out.write(profile_.data(), std::streamsize(profile_.size()));
        out.write(reinterpret_cast<const char*>(extra.data()), std::streamsize(extra.size()));
        out.write(reinterpret_cast<const char*>(image.tokens.data()),
                  std::streamsize(4 * image.tokens.size()));
        out.write(reinterpret_cast<const char*>(image.media.data()),
                  std::streamsize(sizeof(ContextMediaMark) * image.media.size()));
        for (std::uint64_t at = std::uint64_t(shared) * kPageBytes; at < image.bytes;
             at += kPageBytes) {
            out.write(reinterpret_cast<const char*>(image.pages[at / kPageBytes].get()),
                      std::streamsize(std::min<std::uint64_t>(kPageBytes, image.bytes - at)));
        }
    }

    // A record's head up to its bytes, checked against this store's profile and the executor's
    // image size. False when it is not a record of this profile.
    bool read_record_head(std::istream& in, Image& image, ContextImageRecordHeader& head) const {
        if (!in.read(reinterpret_cast<char*>(&head), sizeof(head)) ||
            std::memcmp(head.magic, ContextImageRecordHeader{}.magic, 8) != 0 ||
            head.profile_bytes != profile_.size() || head.extra_bytes > (1U << 20)) {
            return false;
        }
        std::string profile(head.profile_bytes, '\0');
        std::vector<std::byte> extra(head.extra_bytes);
        if (!in.read(profile.data(), std::streamsize(profile.size())) || profile != profile_ ||
            !in.read(reinterpret_cast<char*>(extra.data()), std::streamsize(extra.size())) ||
            head.bytes != image_bytes_(head.position) ||
            std::uint64_t(head.shared_pages) * kPageBytes > head.bytes) {
            return false;
        }
        image.header.position = head.position;
        if (!Codec::read(std::span<const std::byte>(extra), image.header)) { return false; }
        image.tokens.resize(head.prompt_tokens);
        image.media.resize(head.media_units);
        if (!in.read(reinterpret_cast<char*>(image.tokens.data()),
                     std::streamsize(4 * image.tokens.size())) ||
            !in.read(reinterpret_cast<char*>(image.media.data()),
                     std::streamsize(sizeof(ContextMediaMark) * image.media.size()))) {
            return false;
        }
        image.path  = static_cast<PrefixReusePath>(head.path);
        image.bytes = head.bytes;
        return true;
    }

    // A record's bytes into the image's pages from page `first` on, which no copy uses.
    static bool read_bytes(std::istream& in, Image& image, std::size_t first = 0) {
        for (std::uint64_t at = std::uint64_t(first) * kPageBytes; in && at < image.bytes;
             at += kPageBytes) {
            in.read(reinterpret_cast<char*>(image.pages[at / kPageBytes].get()),
                    std::streamsize(std::min<std::uint64_t>(kPageBytes, image.bytes - at)));
        }
        return static_cast<bool>(in);
    }

    [[nodiscard]] static std::string file_name(const Image& image) {
        // FNV-1a over the token ids, the media units and an identity the image has: images of
        // one prompt with other identities are other files, and those without keep their names.
        std::uint64_t hash = 1469598103934665603ULL;
        const auto mix     = [&](std::uint64_t value, int bytes) {
            for (int i = 0; i < bytes; ++i) {
                hash ^= (value >> (8 * i)) & 0xffU;
                hash *= 1099511628211ULL;
            }
        };
        for (const TokenId token : image.tokens) { mix(std::uint32_t(token), 4); }
        for (const ContextMediaMark& mark : image.media) {
            mix(mark.begin, 4);
            mix(mark.count, 4);
            mix(mark.key, 8);
        }
        if (const ContextImageIdentity identity = identity_of(image.header);
            identity != ContextImageIdentity{}) {
            mix(identity[0], 8);
            mix(identity[1], 8);
        }
        char name[40];
        std::snprintf(name, sizeof(name), "%016llx-%u.img", static_cast<unsigned long long>(hash),
                      static_cast<unsigned>(image.tokens.size()));
        return name;
    }

    // Reads the heads of the images a previous run left in the disk tier.
    void scan_disk() {
        for (const auto& entry : std::filesystem::directory_iterator(disk_dir_)) {
            if (entry.path().extension() != ".img") { continue; }
            std::ifstream in(entry.path(), std::ios::binary);
            Image image;
            ContextImageRecordHeader head;
            if (!read_record_head(in, image, head) || head.shared_pages != 0 ||
                index(image.tokens, image.media, identity_of(image.header))) {
                continue;
            }
            image.file      = entry.path();
            image.last_used = ++clock_;
            disk_used_ += entry.file_size();
            images_.push_back(std::move(image));
        }
    }

    // Spill cold files first. The caller drops images left with neither copy.
    void write_file(Image& image) {
        if (disk_dir_.empty() || !image.file.empty() || image.pages.empty()) { return; }
        const std::uint64_t size = record_bytes(image);
        if (size > disk_budget_) { return; }
        while (disk_used_ + size > disk_budget_) {
            Image* oldest = nullptr;
            for (Image& other : images_) {
                if (!other.file.empty() && other.anchor.use_count() <= 1 &&
                    (oldest == nullptr || colder(other, *oldest))) {
                    oldest = &other;
                }
            }
            if (oldest == nullptr || forks(*oldest) > forks(image) ||
                (forks(*oldest) == forks(image) && heat(*oldest) > heat(image))) { return; }
            remove_file(*oldest);
        }
        if (sync_) { sync_(); }
        const auto path      = disk_dir_ / file_name(image);
        const auto temporary = std::filesystem::path(path).concat(".tmp");
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            write_record(out, image);
            if (!out) {
                std::error_code ignored;
                std::filesystem::remove(temporary, ignored);
                return;
            }
        }
        std::error_code failed;
        std::filesystem::rename(temporary, path, failed);
        if (failed) { return; }
        image.file = path;
        disk_used_ += size;
    }

    void remove_file(Image& image) {
        if (image.file.empty()) { return; }
        std::error_code ignored;
        const auto bytes = std::filesystem::file_size(image.file, ignored);
        disk_used_ -= std::min<std::uint64_t>(disk_used_, ignored ? 0 : bytes);
        std::filesystem::remove(image.file, ignored);
        image.file.clear();
    }

    // Reads an image only on disk into host pages, for which the caller has made room.
    bool read_file(Image& image) {
        image.pages = take_pages(image.bytes);
        if (image.pages.empty()) { return false; }
        if (sync_) { sync_(); }
        std::ifstream in(image.file, std::ios::binary);
        Image head;
        ContextImageRecordHeader record;
        if (!read_record_head(in, head, record) || record.shared_pages != 0 ||
            head.tokens != image.tokens || head.media != image.media || !read_bytes(in, image)) {
            give_back(image);
            return false;
        }
        return true;
    }

    std::uint64_t host_budget_ = 0, host_reserve_ = 0, host_used_ = 0;
    std::uint64_t disk_budget_ = 0, disk_used_ = 0;
    bool disk_restore_      = false;
    bool pinning_stopped_   = false;
    std::uint64_t publication_ = 0;
    std::uint64_t clock_       = 0;
    std::uint64_t demand_      = 0;
    std::string profile_;
    std::filesystem::path disk_dir_;
    std::function<std::uint64_t(std::uint32_t)> image_bytes_, stable_bytes_;
    std::function<void()> sync_;
    std::function<std::optional<std::uint64_t>()> pinnable_;
    std::unique_ptr<Behind> behind_; // joined in the destructor, before any page goes
    std::vector<std::unique_ptr<HostPages>> chunks_;
    std::vector<std::byte*> free_pages_;
    // Last, since their pages go back to the free ones: the pages of records not yet written
    // (record()), and the images.
    std::vector<std::shared_ptr<const std::vector<Page>>> lent_;
    std::vector<Image> images_;
};

// The prefix cache file (--prefix-cache-file) of a family's store: read at startup and written at
// a clean stop, each reported through the Engine's diagnostics.
template <class Store>
void restore_prefix_cache(Store& store, const std::filesystem::path& file,
                          std::string_view identity, const DiagnosticObserver& diagnostics) {
    if (file.empty() || !store.enabled()) { return; }
    std::error_code missing;
    if (!std::filesystem::exists(file, missing)) {
        publish_diagnostic(diagnostics, DiagnosticLevel::Info,
                           "prefix cache: %s does not exist yet; it is written at a clean stop",
                           file.string().c_str());
        return;
    }
    const auto started       = std::chrono::steady_clock::now();
    const std::uint32_t kept = store.load_file(file, identity);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    if (kept == 0) {
        publish_diagnostic(diagnostics, DiagnosticLevel::Warning,
                           "prefix cache not restored: %s holds no image of this build, model and "
                           "configuration",
                           file.string().c_str());
        return;
    }
    std::error_code unknown;
    const auto bytes = std::filesystem::file_size(file, unknown);
    publish_diagnostic(diagnostics, DiagnosticLevel::Info,
                       "prefix cache restored: %u image%s from %.1f MiB in %.1f s", kept,
                       kept == 1 ? "" : "s",
                       unknown ? 0.0 : static_cast<double>(bytes) / 1048576.0, seconds);
}

template <class Store>
void save_prefix_cache(Store& store, const std::filesystem::path& file, std::string_view identity,
                       const PrefixCacheSaveControl& control,
                       const DiagnosticObserver& diagnostics) {
    const auto started                       = std::chrono::steady_clock::now();
    const std::optional<std::uint32_t> saved = store.save_file(file, identity, control);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    if (!saved) {
        publish_diagnostic(diagnostics, DiagnosticLevel::Warning,
                           "prefix cache not saved: the save failed or was abandoned");
        return;
    }
    std::error_code unknown;
    const auto bytes = std::filesystem::file_size(file, unknown);
    publish_diagnostic(diagnostics, DiagnosticLevel::Info,
                       "prefix cache saved: %u image%s, %.1f MiB in %.1f s", *saved,
                       *saved == 1 ? "" : "s",
                       unknown ? 0.0 : static_cast<double>(bytes) / 1048576.0, seconds);
}

// A clean stop's write of the images only in host pages to the disk tier, reported.
template <class Store>
void spill_to_disk_tier(Store& store, const DiagnosticObserver& diagnostics) {
    if (!store.has_disk_tier()) { return; }
    const auto [written, bytes] = store.spill_to_disk();
    if (written != 0) {
        publish_diagnostic(diagnostics, DiagnosticLevel::Info,
                           "disk tier: %u image%s, %.1f MiB written at the stop", written,
                           written == 1 ? "" : "s", static_cast<double>(bytes) / 1048576.0);
    }
}

} // namespace ninfer::runtime
