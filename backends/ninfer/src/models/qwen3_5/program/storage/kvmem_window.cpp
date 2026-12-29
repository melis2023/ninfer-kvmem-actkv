#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/context.h"
#include "models/qwen3_5/program/context_work.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include "kvmem/graph_recall.hpp"
#include "kvmem/query_policy.hpp"

namespace ninfer::models::qwen3_5::detail {
namespace {
constexpr std::uint32_t page_tokens = 64;
std::atomic<std::uint64_t> next_window_session{1};

std::uint32_t valid_columns(std::uint32_t logical_page, std::uint32_t frontier) {
    return std::min(page_tokens, frontier - logical_page * page_tokens);
}
} // namespace

// This bridge borrows Program's existing native pool, address space, stream and
// reservation. It owns no device allocator. Its lifetime is one safe boundary;
// durable history and versions travel with SequenceState.
class WindowMemoryBackend final : public kvmem::MemoryBackend {
public:
    WindowMemoryBackend(ProgramImpl& program, SequenceState& sequence, std::uint32_t end, bool resident_native = false)
        : program(program), sequence(sequence), end(end), resident_native(resident_native),
          layout(plan_host_kv_page_layout(program.text_kv_pages->physical_pool().geometry())) {
        if (program.backend_kv_pages) {
            if (sequence.mtp_kv_valid != sequence.text_kv_valid) {
                throw std::logic_error("KVMem dual-pool transfer requires a committed safe boundary");
            }
            mtp_layout = plan_host_kv_page_layout(program.backend_kv_pages->physical_pool().geometry());
        }
        page_bytes = layout.page_stride + (mtp_layout ? mtp_layout->page_stride : 0);
        auto& stamp = sequence.window.stamp;
        if (!stamp.session.id) {
            stamp = {true, {next_window_session.fetch_add(1), 1}, 1, 0, 0, 1};
        }
        if (!stamp.valid) { throw std::logic_error("KVMem sequence requires fresh prefill"); }
        if (stamp.frontier != sequence.text_kv_valid) {
            stamp.frontier = sequence.text_kv_valid;
            ++stamp.history_revision;
        }
        const auto count = kv_pages_for_tokens(sequence.text_kv_valid);
        // Append preparation may already own buffers for the next GPU chunk.
        // Keep them until publication or explicit history truncation.
        if (sequence.window.archive.size() < count) sequence.window.archive.resize(count);
        if (sequence.window.host_versions.size() < count) sequence.window.host_versions.resize(count);
    }

    kvmem::MemoryDescriptor descriptor() const override {
        kvmem::MemoryDescriptor d;
        std::string model_id;
        constexpr char hex[] = "0123456789abcdef";
        for (const auto value : program.parameters.model.info().artifact_id) {
            const auto byte = std::to_integer<unsigned char>(value);
            model_id += hex[byte >> 4]; model_id += hex[byte & 15];
        }
        d.identity = {"ninfer", program.backend_kv_pages ? "kvmem-main-mtp-pages-v2" : "kvmem-native-pages-v1",
            model_id, "qwen3.5-kvmem-state-image-v3"};
        const char* layout_name = nullptr;
        switch (program.kv_storage) {
        case KvCacheStorage::BFloat16: layout_name = "ninfer.bf16.page.v1"; break;
        case KvCacheStorage::Int8Group64: layout_name = "ninfer.int8-g64.page.v1"; break;
        case KvCacheStorage::Fp8E4M3Row256: layout_name = "ninfer.fp8-e4m3-row256.page.v1"; break;
        case KvCacheStorage::Nvfp4Group16: layout_name = "ninfer.nvfp4-g16.page.v1"; break;
        case KvCacheStorage::Fp8KeyNvfp4Value: layout_name = "ninfer.k8v4-fp8-nvfp4.page.v1"; break;
        case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
            layout_name = "ninfer.rk8v4-k64-v32.page.v1";
            break;
        case KvCacheStorage::RotatedLloyd4KeyInt4Value:
            layout_name = "ninfer.rk4v4-lloyd-k64-v32.page.v1";
            break;
        case KvCacheStorage::RotatedInt4KeyInt4ValueE8:
            layout_name = "ninfer.rk4v4-e8-k64-v32.page.v1";
            break;
        case KvCacheStorage::RotatedE8RootKeyInt4Value:
            layout_name = "ninfer.rk2v4-e8-root-k64-v32.page.v1";
            break;
        default: throw std::logic_error("Unsupported KVMem native KV storage");
        }
        d.layout = {layout_name, 1, page_tokens, page_bytes, 256, {}};
        const auto& config = program.parameters.model.config().text;
        const std::uint32_t planes = program.kv_storage == KvCacheStorage::BFloat16 ? 2 : 4;
        const kvmem::PayloadPlaneKind kinds[] = {kvmem::PayloadPlaneKind::Key,
            kvmem::PayloadPlaneKind::Value, kvmem::PayloadPlaneKind::KeyScale,
            kvmem::PayloadPlaneKind::ValueScale};
        std::size_t ordinal = 0;
        for (std::uint32_t layer = 0; layer < config.layer_types.size(); ++layer) {
            if (config.layer_types[layer] != MixerKind::FullAttention) { continue; }
            for (std::uint32_t kind = 0; kind < planes; ++kind) {
                const auto& plane = layout.planes.at(ordinal++);
                d.layout.planes.push_back({layer, kinds[kind], plane.offset,
                    plane.page_payload_bytes, 1, 0});
            }
        }
        if (ordinal != layout.planes.size()) { throw std::logic_error("KVMem plane inventory mismatch"); }
        if (mtp_layout) {
            for (std::uint32_t kind = 0; kind < planes; ++kind) {
                const auto& plane = mtp_layout->planes.at(kind);
                d.layout.planes.push_back({static_cast<std::uint32_t>(config.layer_types.size()),
                    kinds[kind], layout.page_stride + plane.offset, plane.page_payload_bytes, 1, 0});
            }
        }
        d.capabilities = {page_tokens, program.capacity, true, true, true, false, false, false};
        return d;
    }

    kvmem::MemorySnapshot snapshot() const override {
        kvmem::MemorySnapshot s;
        s.stamp = stamp();
        const auto count = kv_pages_for_tokens(sequence.text_kv_valid);
        for (std::uint32_t id = 0; id < count; ++id) {
            const auto columns = valid_columns(id, sequence.text_kv_valid);
            s.blocks.push_back({{s.stamp.session, id, id * page_tokens, columns, columns, 0},
                sequence.window.host_versions.at(id)});
        }
        for (auto id : sequence.window.pages) {
            if (id < count) { s.resident.push_back(id); }
        }
        return s;
    }
    kvmem::MemoryStamp stamp() const noexcept override { return sequence.window.stamp; }
    std::unique_ptr<kvmem::MemoryTransfer> prepare(const kvmem::WorkingSetPlan&) override;
    void invalidate() noexcept override { sequence.window.stamp.valid = false; }

    ProgramImpl& program;
    SequenceState& sequence;
    std::uint32_t end;
    bool resident_native = false; // materialization owns RAM leases through restore
    HostKVPageLayout layout;
    std::optional<HostKVPageLayout> mtp_layout;
    std::size_t page_bytes = 0;
};

class WindowMemoryTransfer final : public kvmem::MemoryTransfer {
public:
    WindowMemoryTransfer(WindowMemoryBackend& backend, const kvmem::WorkingSetPlan& plan,
                         bool verify_restore = true)
        : backend(backend), plan(plan), asynchronous(backend.program.memory_io &&
              backend.program.kvmem_options.disk_bytes && verify_restore && !backend.resident_native) {
        auto& seq = backend.sequence;
        auto& p = backend.program;
        const auto count = kv_pages_for_tokens(seq.text_kv_valid);
        pending.resize(count);
        // Rebuilding a native compact address space also moves retained pages.
        // Reserve their host records up front and include them in physical H and logical history admission.
        // Complete host copies are reused; only the changed tail is copied again.
        std::uint64_t bytes = seq.window.payload_bytes;
        for (std::uint32_t slot = 0; slot < seq.window.pages.size(); ++slot) {
            const auto id = seq.window.pages[slot];
            if (id >= count) { continue; }
            if (!seq.window.archive[id]) {
                if (bytes > p.memory_retained_budget ||
                    backend.page_bytes > p.memory_retained_budget - bytes) {
                    throw kvmem::MemoryError(kvmem::MemoryErrorCode::BudgetExceeded,
                        "KVMem retained payload budget exhausted before transfer");
                }
                bytes += backend.page_bytes;
                if (!asynchronous) pending[id] = p.memory_payload_storage.allocate(backend.page_bytes);
            }
            if (seq.window.host_versions[id] != valid_columns(id, seq.text_kv_valid)) {
                spill_ids.push_back(id);
                spill_slots.push_back(slot);
                sources.push_back(p.text_kv_addresses->physical_page(seq.kv->text, slot));
                source_epochs.push_back(p.text_kv_addresses->content_epoch(seq.kv->text, slot));
                if (backend.mtp_layout) {
                    mtp_sources.push_back(p.backend_kv_addresses->physical_page(*seq.kv->backend, slot));
                    mtp_source_epochs.push_back(p.backend_kv_addresses->content_epoch(*seq.kv->backend, slot));
                }
            }
        }
        prepared_payload_bytes = bytes;
        for (const auto& block : plan.next.blocks) {
            const auto id = static_cast<std::uint32_t>(block.block.id);
            if (!record(id) && (!asynchronous || std::find(spill_ids.begin(), spill_ids.end(), id) == spill_ids.end()))
                throw std::logic_error("KVMem selected page has no native payload");
            selected.push_back(id);
        }
        if (seq.text_kv_valid % page_tokens &&
            (selected.empty() || selected.back() != seq.text_kv_valid / page_tokens)) {
            throw std::logic_error("KVMem partial append page must remain the last selected page");
        }
        const auto rows = std::max(spill_ids.size(), selected.size());
        if (rows > p.kvmem_window_tokens / page_tokens) {
            throw std::logic_error("KVMem staging exceeds its physical window");
        }
        const auto staging_bytes = rows * backend.page_bytes;
        if (staging_bytes && (!p.memory_kv_staging || p.memory_kv_staging->size() < staging_bytes)) {
            p.memory_kv_staging = std::make_unique<PinnedHostBuffer>(staging_bytes);
        }
        // Only this bounded buffer participates in CUDA host transfers. Archive
        // records are byte-preserving pageable RAM and are never CUDA-registered.
        auto* staging = p.memory_kv_staging
            ? static_cast<std::byte*>(p.memory_kv_staging->data()) : nullptr;
        for (std::size_t i = 0; i < spill_ids.size(); ++i)
            spill_records.push_back(staging + i * backend.page_bytes);
        for (std::size_t i = 0; i < selected.size(); ++i)
            restore_records.push_back(staging + i * backend.page_bytes);
        if (verify_restore && p.kvmem_options.verify_transfers) {
            const auto bytes_state = p.state_images->host_layout().image_bytes;
            before = std::make_unique<PinnedHostBuffer>(bytes_state);
            after = std::make_unique<PinnedHostBuffer>(bytes_state);
            checked = std::make_unique<PinnedHostBuffer>(selected.size() * backend.page_bytes);
            std::memset(before->data(), 0, bytes_state);
            std::memset(after->data(), 0, bytes_state);
            std::memset(checked->data(), 0, selected.size() * backend.page_bytes);
        }
    }

    void start_spill() override {
        auto& p = backend.program;
        auto& seq = backend.sequence;
        bind_staging();
        // Every row is a slot of the one pinned batch: logical page IDs are not allocation
        // groups, so leave record_groups empty to keep physical run merging enabled.
        const std::span<const std::uint32_t> record_groups;
        if (!spill_ids.empty())
            std::memset(p.memory_kv_staging->data(), 0, spill_ids.size() * backend.page_bytes);
        if (before) {
            std::array<std::byte*, 1> rows{static_cast<std::byte*>(before->data())};
            p.state_images->copy_to_host_segments(p.state_store->physical_slot(seq.state.write),
                rows, p.state_images->host_layout().image_bytes, p.compute_streams);
        }
        p.text_kv_pages->physical_pool().copy_to_host_records(sources, spill_records,
            record_groups, backend.layout, p.compute_streams);
        if (backend.mtp_layout) {
            std::vector<std::byte*> mtp_records;
            for (auto* record : spill_records) mtp_records.push_back(record + backend.layout.page_stride);
            p.backend_kv_pages->physical_pool().copy_to_host_records(mtp_sources, mtp_records,
                record_groups, *backend.mtp_layout, p.compute_streams);
        }
        p.device.synchronize();
        for (std::size_t i = 0; i < spill_ids.size(); ++i) {
            if (source_epochs[i] != p.text_kv_addresses->content_epoch(seq.kv->text, spill_slots[i])) {
                throw std::logic_error("KVMem source epoch changed during spill");
            }
            if (backend.mtp_layout && mtp_source_epochs[i] !=
                p.backend_kv_addresses->content_epoch(*seq.kv->backend, spill_slots[i])) {
                throw std::logic_error("KVMem MTP source epoch changed during spill");
            }
            if (!asynchronous) {
                auto* destination = record(spill_ids[i]);
                destination->write(0, spill_records[i], backend.page_bytes);
                if (valid_columns(spill_ids[i], seq.text_kv_valid) == page_tokens) destination->seal();
            }
        }
        if (asynchronous) {
            storage_work = std::make_shared<StorageWork>(p.memory_payload_storage, backend.page_bytes);
            auto& work = *storage_work;
            work.records.resize(pending.size());
            work.spill_ids = spill_ids;
            work.selected = selected;
            work.sources.resize(selected.size());
            auto scratch = p.memory_transfer_storage.reserve((spill_ids.size() + selected.size()) * backend.page_bytes);
            work.captured = scratch.allocate(spill_ids.size() * backend.page_bytes);
            work.restored = scratch.allocate(selected.size() * backend.page_bytes);
            for (std::size_t i = 0; i < spill_ids.size(); ++i) {
                std::memcpy(work.captured.writable_data() + i * backend.page_bytes, spill_records[i], backend.page_bytes);
                // Old partial pages remain recoverable until publication, but
                // their storage tier may change while the new copy is prepared.
                if (auto* old = record(spill_ids[i])) old->seal();
            }
            for (std::size_t i = 0; i < selected.size(); ++i) {
                if (std::find(spill_ids.begin(), spill_ids.end(), selected[i]) != spill_ids.end()) continue;
                auto* source = record(selected[i]);
                source->seal();
                work.sources[i] = source->source();
            }
            ticket = p.memory_io->submit(work.captured.size() + work.restored.size(), [work = storage_work] {
                for (std::size_t i = 0; i < work->spill_ids.size(); ++i) {
                    auto& destination = work->records[work->spill_ids[i]];
                    destination = work->storage.allocate(work->stride, work->captured.data() + i * work->stride);
                    destination.seal();
                }
                for (std::size_t i = 0; i < work->selected.size(); ++i) {
                    auto* destination = work->restored.writable_data() + i * work->stride;
                    if (const auto& record = work->records[work->selected[i]]; record)
                        record.read(0, destination, work->stride);
                    else work->sources[i].read(0, destination, work->stride);
                }
            });
            seq.window.pending_window_io = ticket;
            return;
        }
        publish_host();
    }

    kvmem::TransferPoll poll() override {
        if (asynchronous && !host_published) {
            if (!ticket.ready()) return {kvmem::TransferStatus::Pending, {}};
            try {
                ticket.wait();
                pending = std::move(storage_work->records);
                publish_host();
            } catch (const std::exception& error) {
                return {kvmem::TransferStatus::Failed, error.what()};
            }
        }
        return {kvmem::TransferStatus::Complete, {}};
    }

    void publish_host() {
        auto& seq = backend.sequence;
        for (std::size_t id = 0; id < pending.size(); ++id) {
            if (pending[id]) { seq.window.archive[id] = std::move(pending[id]); }
        }
        for (auto id : spill_ids) { seq.window.host_versions[id] = valid_columns(id, seq.text_kv_valid); }
        seq.window.payload_bytes = prepared_payload_bytes;
        seq.window.spilled_bytes += spill_ids.size() * backend.page_bytes;
        host_published = true;
    }

    void start_restore() override {
        auto& p = backend.program;
        auto& seq = backend.sequence;
        bind_staging();
        if (asynchronous) {
            if (!host_published) throw std::logic_error("KVMem restored before storage completion");
            if (storage_work->restored.size())
                std::memcpy(p.memory_kv_staging->data(), storage_work->restored.data(), storage_work->restored.size());
        } else {
            for (std::size_t i = 0; i < selected.size(); ++i) {
                record(selected[i])->read(0,
                    static_cast<std::byte*>(p.memory_kv_staging->data()) + i * backend.page_bytes, backend.page_bytes);
            }
        }
        destructive = true;
        p.text_kv_addresses->destructive_truncate(seq.kv->text, 0);
        const auto compact_end = static_cast<std::uint32_t>(plan.next.visible_tokens) + backend.end - seq.text_kv_valid;
        p.text_kv_addresses->ensure_mapped_to_tokens(seq.kv->text, compact_end, p.compute_streams);
        if (backend.mtp_layout) {
            p.backend_kv_addresses->destructive_truncate(*seq.kv->backend, 0);
            p.backend_kv_addresses->ensure_mapped_to_tokens(*seq.kv->backend, compact_end, p.compute_streams);
        }
        std::vector<DeviceKVPageHandle> destinations;
        for (std::uint32_t i = 0; i < selected.size(); ++i) {
            destinations.push_back(p.text_kv_addresses->physical_page(seq.kv->text, i));
        }
        const std::span<const std::uint32_t> record_groups;
        auto& pool = p.text_kv_pages->physical_pool();
        pool.copy_from_host_records(restore_records, record_groups, destinations, backend.layout, p.compute_streams);
        std::vector<DeviceKVPageHandle> mtp_destinations;
        if (backend.mtp_layout) {
            std::vector<const std::byte*> mtp_records;
            for (std::size_t i = 0; i < selected.size(); ++i) {
                mtp_destinations.push_back(p.backend_kv_addresses->physical_page(*seq.kv->backend,
                    static_cast<std::uint32_t>(i)));
                mtp_records.push_back(restore_records[i] + backend.layout.page_stride);
            }
            p.backend_kv_pages->physical_pool().copy_from_host_records(mtp_records, record_groups,
                mtp_destinations, *backend.mtp_layout, p.compute_streams);
        }
        p.device.synchronize();
        if (checked) {
            std::vector<std::byte*> rows;
            for (std::size_t i = 0; i < selected.size(); ++i) {
                rows.push_back(static_cast<std::byte*>(checked->data()) + i * backend.page_bytes);
            }
            pool.copy_to_host_records(destinations, rows, {}, backend.layout, p.compute_streams);
            if (backend.mtp_layout) {
                std::vector<std::byte*> mtp_rows;
                for (auto* record : rows) mtp_rows.push_back(record + backend.layout.page_stride);
                p.backend_kv_pages->physical_pool().copy_to_host_records(mtp_destinations, mtp_rows,
                    {}, *backend.mtp_layout, p.compute_streams);
            }
            std::array<std::byte*, 1> state{static_cast<std::byte*>(after->data())};
            p.state_images->copy_to_host_segments(p.state_store->physical_slot(seq.state.write),
                state, p.state_images->host_layout().image_bytes, p.compute_streams);
            p.device.synchronize();
            for (std::size_t i = 0; i < rows.size(); ++i) {
                if (std::memcmp(rows[i], restore_records[i], backend.page_bytes)) {
                    throw std::logic_error("KVMem native payload changed during restore");
                }
            }
            if (std::memcmp(before->data(), after->data(), p.state_images->host_layout().image_bytes)) {
                throw std::logic_error("KVMem page transfer changed recurrent state");
            }
        }
        seq.window.restored_bytes += selected.size() * backend.page_bytes;
    }

    void publish(const kvmem::ExecutionView& view) override {
        auto& p = backend.program;
        auto& seq = backend.sequence;
        p.text_kv_addresses->commit_frontier(seq.kv->text, static_cast<std::uint32_t>(view.visible_tokens));
        if (backend.mtp_layout) {
            p.backend_kv_addresses->commit_frontier(*seq.kv->backend,
                static_cast<std::uint32_t>(view.visible_tokens));
            // The earlier proposal was generated against the previous view. Rebuild
            // it from the next verified anchor instead of publishing stale drafts.
            seq.mtp_draft_count = 0;
        }
        seq.window.removed_tokens = seq.text_kv_valid - static_cast<std::uint32_t>(view.visible_tokens);
        seq.window.pages = std::move(selected);
        seq.window.stamp = view.stamp;
        ++seq.window.swaps;
        published = true;
        if (p.kvmem_options.verify_transfers) {
            std::fprintf(stderr, "KVMEM_NATIVE_VIEW logical=%u compact=%llu physical_pages=%u host_bytes=%llu swap=%u payload_exact=1 state_exact=1\n",
                seq.text_kv_valid, static_cast<unsigned long long>(view.visible_tokens),
                p.text_kv_pages->physical_pool().allocated_pages(),
                static_cast<unsigned long long>(seq.window.payload_bytes), seq.window.swaps);
        }
    }

    kvmem::AbortResult abort() noexcept override {
        // Cancellation never publishes a partial restore. Drain a started
        // CPU task before the caller may reuse this sequence's old records.
        if (asynchronous) {
            ticket.cancel();
            try { ticket.wait(); } catch (...) {}
        }
        try { backend.program.device.synchronize(); }
        catch (...) { backend.invalidate(); return kvmem::AbortResult::SessionInvalidated; }
        if (destructive && !published) {
            backend.invalidate();
            return kvmem::AbortResult::SessionInvalidated;
        }
        return kvmem::AbortResult::PreviousViewPreserved;
    }

private:
    struct StorageWork {
        StorageWork(const kvmem::HostKvStorage& storage, std::size_t stride) : storage(storage), stride(stride) {}
        kvmem::HostKvStorage storage;
        std::size_t stride;
        std::vector<std::uint32_t> spill_ids, selected;
        std::vector<KvmemHostRecord> records;
        std::vector<kvmem::HostKvSource> sources;
        KvmemHostRecord captured, restored;
    };
    void bind_staging() {
        auto* staging = backend.program.memory_kv_staging
            ? static_cast<std::byte*>(backend.program.memory_kv_staging->data()) : nullptr;
        spill_records.clear(); restore_records.clear();
        for (std::size_t i = 0; i < spill_ids.size(); ++i) spill_records.push_back(staging + i * backend.page_bytes);
        for (std::size_t i = 0; i < selected.size(); ++i) restore_records.push_back(staging + i * backend.page_bytes);
    }
    KvmemHostRecord* record(std::uint32_t id) {
        if (pending.at(id)) return &pending[id];
        auto & archived = backend.sequence.window.archive.at(id);
        return archived ? &archived : nullptr;
    }
    WindowMemoryBackend& backend;
    kvmem::WorkingSetPlan plan;
    std::vector<KvmemHostRecord> pending;
    std::vector<std::uint32_t> spill_ids, spill_slots, selected;
    std::vector<DeviceKVPageHandle> sources, mtp_sources;
    std::vector<std::uint64_t> mtp_source_epochs;
    std::vector<std::uint64_t> source_epochs;
    std::vector<std::byte*> spill_records;
    std::vector<const std::byte*> restore_records;
    std::unique_ptr<PinnedHostBuffer> before, after, checked;
    std::uint64_t prepared_payload_bytes = 0;
    const bool asynchronous;
    bool host_published = false;
    std::shared_ptr<StorageWork> storage_work;
    kvmem::StorageTicket ticket;
    bool destructive = false, published = false;
};

std::unique_ptr<kvmem::MemoryTransfer> WindowMemoryBackend::prepare(const kvmem::WorkingSetPlan& plan) {
    if (!(plan.expected == stamp())) { throw std::logic_error("KVMem plan is stale"); }
    return std::make_unique<WindowMemoryTransfer>(*this, plan);
}

std::vector<std::uint32_t> ProgramImpl::memory_image_pages(const PreparedPromptData& prompt) const {
    std::vector<std::uint32_t> pages;
    for (const auto& item : prompt.vision_items) {
        if (item.modality != PromptModality::Image) {
            throw RequestError(RequestErrorKind::InvalidMedia, "KVMem currently supports images, not video");
        }
        for (const auto& span : item.token_spans) {
            if (!span.count || span.begin > prompt.token_ids.size() ||
                span.count > prompt.token_ids.size() - span.begin) {
                throw std::logic_error("KVMem received an invalid image token span");
            }
            const auto last = (span.begin + span.count - 1) / page_tokens;
            for (auto id = span.begin / page_tokens; id <= last; ++id)
                pages.push_back(static_cast<std::uint32_t>(id));
        }
    }
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    if (!pages.empty()) {
        std::uint32_t extra_sink = 0;
        for (std::uint32_t id = 0; id < kvmem_options.sink_blocks(); ++id) {
            if (!std::binary_search(pages.begin(), pages.end(), id)) ++extra_sink;
        }
        // Recent pages include the mandatory partial append tail; startup requires at least one.
        const auto tail_pages = kvmem_options.recent_blocks();
        if (pages.size() + extra_sink + tail_pages > kvmem_options.selected_tokens / page_tokens) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                "KVMem selection budget cannot retain complete image regions; increase the budget or reduce image resolution");
        }
    }
    return pages;
}

void ProgramImpl::retain_prompt_spans(SequenceState& sequence,
                                      const PreparedPromptData& prompt) noexcept {
    try {
        auto& window = sequence.window;
        if (!kvmem_window_tokens || !kvmem_options.keep) {
            window.keep_system_pages.clear();
            window.keep_tool_pages.clear();
            window.keep_task_pages.clear();
            window.keep_brief_pages.clear();
            window.keep_sink_pages.clear();
            return;
        }
        const std::uint32_t total_pages = kv_pages_for_tokens(prompt.token_ids.size());
        if (total_pages == 0) { return; }
        const std::uint32_t keep = kvmem_options.selected_tokens / page_tokens;
        if (!keep) { return; }
        const std::uint32_t system_cap = std::max(1U, keep * 10U / 100U);
        const std::uint32_t tool_cap   = std::max(1U, keep * 40U / 100U);
        const std::uint32_t task_cap   = std::max(1U, keep * 5U / 100U);
        const std::uint32_t brief_cap  = std::max(1U, keep * 3U / 100U);

        const auto span_pages = [&](const TokenSpan& span, std::uint32_t cap, bool pin_tail,
                                    std::vector<std::uint32_t>& pages) {
            if (span.count == 0 || cap == 0) { return; }
            const std::uint64_t token_end = std::min<std::uint64_t>(
                static_cast<std::uint64_t>(span.begin) + span.count, prompt.token_ids.size());
            if (token_end <= span.begin) { return; }
            const std::uint32_t first = static_cast<std::uint32_t>(span.begin) / page_tokens;
            const std::uint32_t last =
                static_cast<std::uint32_t>((token_end + page_tokens - 1U) / page_tokens);
            if (last <= first) { return; }
            if (last - first <= cap) {
                for (auto page = first; page < last; ++page) pages.push_back(page);
                return;
            }
            if (!pin_tail) {
                for (auto page = first; page < first + cap; ++page) pages.push_back(page);
                return;
            }
            pages.push_back(first);
            const std::uint32_t tail_begin = last - (cap - 1U);
            for (auto page = tail_begin; page < last; ++page) pages.push_back(page);
        };

        const std::uint32_t first_user =
            prompt.first_user_region ? prompt.first_user_region->begin
                                     : static_cast<std::uint32_t>(prompt.token_ids.size());
        TokenSpan system_span{0, 0};
        if (prompt.tools_region) {
            const std::uint32_t tools_begin = prompt.tools_region->begin;
            const std::uint32_t tools_end =
                static_cast<std::uint32_t>(prompt.tools_region->begin + prompt.tools_region->count);
            if (tools_begin <= page_tokens && tools_end < first_user) {
                system_span = TokenSpan{tools_end, first_user - tools_end};
            } else if (tools_begin > 0) {
                system_span = TokenSpan{0, std::min(tools_begin, first_user)};
            }
        } else if (first_user > 0) {
            system_span = TokenSpan{0, first_user};
        }

        std::vector<std::uint32_t> system;
        std::vector<std::uint32_t> tools;
        std::vector<std::uint32_t> task;
        std::vector<std::uint32_t> brief;
        span_pages(system_span, system_cap, false, system);
        if (prompt.tools_region) span_pages(*prompt.tools_region, tool_cap, true, tools);
        // Pin the trailing tool-call/result messages with the tool definitions. Errors and
        // successful mutations are pinned separately: an edit failure must stay visible, or the
        // model re-reads the same large file and repeats the same edit after compaction.
        const std::uint32_t tool_error_cap    = std::max(1U, keep * 3U / 100U);
        const std::uint32_t tool_mutation_cap = std::max(1U, keep * 3U / 100U);
        const std::uint32_t tool_example_cap  = std::max(1U, keep * 8U / 100U);
        std::size_t tool_message_count        = 0;
        const auto add_tool_kind = [&](PreparedPromptData::ToolMessageKind kind,
                                       std::uint32_t cap, std::size_t limit,
                                       std::vector<std::uint32_t>& out) {
            if (limit == 0 || cap == 0) { return; }
            std::vector<const PreparedPromptData::ToolMessageSpan*> selected;
            for (auto it = prompt.memory_tool_messages.rbegin();
                 it != prompt.memory_tool_messages.rend() && selected.size() < limit; ++it) {
                if (it->kind == kind) { selected.push_back(&*it); }
            }
            if (selected.empty()) { return; }
            const std::uint32_t per_message_cap = std::max(
                1U, cap / static_cast<std::uint32_t>(selected.size()));
            for (const auto* entry : selected) {
                span_pages(entry->span, per_message_cap, true, out);
            }
        };
        add_tool_kind(PreparedPromptData::ToolMessageKind::Error, tool_error_cap,
                      kvmem_options.tool_recent_errors, tools);
        add_tool_kind(PreparedPromptData::ToolMessageKind::Mutation, tool_mutation_cap,
                      kvmem_options.tool_recent_mutations, tools);
        // Successful loads are their own anchor: WorkBuddy re-issues the same Read
        // even after it succeeded, and the ordinary recent window can evict it.
        std::size_t tool_success_count = 0;
        {
            std::vector<const PreparedPromptData::ToolMessageSpan*> selected;
            std::unordered_set<std::string> seen_success;
            for (auto it = prompt.memory_tool_successes.rbegin();
                 it != prompt.memory_tool_successes.rend() &&
                 selected.size() < kvmem_options.tool_recent_successes; ++it) {
                const std::string key = it->tool_name + "\n" + it->file_key;
                if (!it->file_key.empty() && !seen_success.insert(key).second) {
                    continue;
                }
                selected.push_back(&*it);
            }
            tool_success_count = selected.size();
            if (!selected.empty()) {
                const std::uint32_t tool_success_cap = std::max(1U, keep * 4U / 100U);
                const std::uint32_t per_success_cap = std::max(
                    1U, tool_success_cap / static_cast<std::uint32_t>(selected.size()));
                for (const auto* entry : selected) {
                    span_pages(entry->span, per_success_cap, true, tools);
                }
            }
        }
        {
            std::vector<const PreparedPromptData::ToolMessageSpan*> selected;
            std::unordered_set<std::string> seen_read_files;
            for (auto it = prompt.memory_tool_messages.rbegin();
                 it != prompt.memory_tool_messages.rend() &&
                 selected.size() < kvmem_options.tool_recent_messages; ++it) {
                if (it->kind != PreparedPromptData::ToolMessageKind::Call &&
                    it->kind != PreparedPromptData::ToolMessageKind::Result &&
                    it->kind != PreparedPromptData::ToolMessageKind::Read) {
                    continue;
                }
                // One read of a large file is enough. Repeated reads of the same file crowd out
                // the mutation and error messages that would actually break the loop.
                if (it->kind == PreparedPromptData::ToolMessageKind::Read &&
                    !it->file_key.empty() &&
                    !seen_read_files.insert(it->file_key).second) {
                    continue;
                }
                selected.push_back(&*it);
            }
            tool_message_count = selected.size();
            if (!selected.empty()) {
                const std::uint32_t per_message_cap = std::max(
                    1U, tool_example_cap / static_cast<std::uint32_t>(selected.size()));
                for (const auto* entry : selected) {
                    span_pages(entry->span, per_message_cap, true, tools);
                }
            }
        }
        if (prompt.memory_query) span_pages(*prompt.memory_query, task_cap, true, task);
        if (prompt.first_user_region) span_pages(*prompt.first_user_region, brief_cap, true, brief);

        const std::uint32_t sink_cap = std::max(1U, keep * 10U / 100U);
        std::vector<std::uint32_t> dynamic_sink;
        const std::uint32_t first_user_page =
            first_user > 0 ? static_cast<std::uint32_t>(first_user / page_tokens)
                           : total_pages;
        const std::uint32_t sink_end =
            std::min({first_user_page, total_pages, sink_cap});
        for (std::uint32_t page = 0; page < sink_end; ++page) dynamic_sink.push_back(page);

        const auto replace = [total_pages](std::vector<std::uint32_t>& destination,
                                           std::vector<std::uint32_t> source) {
            source.erase(std::remove_if(source.begin(), source.end(),
                                        [total_pages](std::uint32_t page) {
                                            return page >= total_pages;
                                        }), source.end());
            std::sort(source.begin(), source.end());
            source.erase(std::unique(source.begin(), source.end()), source.end());
            destination.swap(source);
        };
        replace(window.keep_system_pages, std::move(system));
        replace(window.keep_tool_pages, std::move(tools));
        replace(window.keep_task_pages, std::move(task));
        replace(window.keep_brief_pages, std::move(brief));
        replace(window.keep_sink_pages, std::move(dynamic_sink));
        if (kvmem_options.verify_transfers) {
            std::fprintf(stderr,
                         "KVMEM_PROMPT_PIN system=%zu tools=%zu tool_msgs=%zu tool_success=%zu "
                         "task=%zu brief=%zu sink=%zu pages=%u\n",
                         window.keep_system_pages.size(), window.keep_tool_pages.size(),
                         tool_message_count, tool_success_count, window.keep_task_pages.size(),
                         window.keep_brief_pages.size(), window.keep_sink_pages.size(),
                         total_pages);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "KVMEM_PROMPT_PIN skipped: %s\n", error.what());
    } catch (...) {
        std::fprintf(stderr, "KVMEM_PROMPT_PIN skipped: unknown error\n");
    }
}

// Hybrid lexical recall: pages holding a token bigram of the user's question are kept as
// mandatory pages beside the attention-scored ones. A short question carries too few query
// rows for page-softmax alone to surface a distant page whose text matches it, while exact
// token n-grams in the history make that page visible without changing the question.
// KVMEM_LEXICAL_PAGES=0 disables it.
void ProgramImpl::choose_lexical_pages(SequenceState& sequence,
                                       const PreparedPromptData& prompt) noexcept {
    try {
        auto& window = sequence.window;
        window.lexical_pages.clear();
        if (!kvmem_window_tokens || prompt.token_ids.empty()) { return; }
        if (const char* env = std::getenv("KVMEM_LEXICAL_PAGES")) {
            if (env[0] == '0') { return; }
        }
        const auto& tokens = prompt.token_ids;
        const std::size_t total = tokens.size();
        const auto query = memory_query_span(prompt);
        const std::size_t qb = std::min<std::size_t>(query.begin, total);
        const std::size_t qe = std::min<std::size_t>(qb + query.count, total);
        if (qe <= qb) { return; }
        const std::uint32_t budget =
            static_cast<std::uint32_t>(kvmem_options.selected_tokens / page_tokens);
        const std::uint32_t pages = kv_pages_for_tokens(static_cast<std::uint32_t>(qb));
        if (budget == 0 || pages <= budget) { return; }
        const std::uint32_t blocks = static_cast<std::uint32_t>(qb / page_tokens);
        if (blocks == 0) { return; }
        const auto token_id = [&](std::size_t i) {
            return static_cast<std::uint32_t>(tokens[i]);
        };
        const auto bigram_key = [](std::uint32_t a, std::uint32_t b) {
            return (std::uint64_t(a) << 32) | std::uint64_t(b);
        };
        struct Term {
            std::uint32_t df = 0;
            double weight = 0.0;
        };
        std::unordered_map<std::uint64_t, std::uint32_t> term_of;
        std::vector<Term> terms;
        const auto add_term = [&](std::uint64_t key) {
            if (term_of.find(key) != term_of.end()) { return; }
            term_of.emplace(key, std::uint32_t(terms.size()));
            terms.push_back(Term{0, 0.0});
        };
        for (std::size_t i = qb; i + 1 < qe; ++i) {
            add_term(bigram_key(token_id(i), token_id(i + 1)));
        }
        if (terms.empty()) { return; }
        std::vector<std::vector<std::uint32_t>> hits(blocks);
        for (std::uint32_t b = 0; b < blocks; ++b) {
            const std::size_t begin = std::size_t(b) * page_tokens;
            const std::size_t end = begin + page_tokens;
            std::vector<std::uint32_t> matched;
            for (std::size_t i = begin; i + 1 < end; ++i) {
                const auto g = term_of.find(bigram_key(token_id(i), token_id(i + 1)));
                if (g != term_of.end()) { matched.push_back(g->second); }
            }
            if (matched.empty()) { continue; }
            std::sort(matched.begin(), matched.end());
            matched.erase(std::unique(matched.begin(), matched.end()), matched.end());
            for (const auto t : matched) { ++terms[t].df; }
            hits[b] = std::move(matched);
        }
        // Ignore phrases present in more than a few pages (dates and boilerplate): a bracketed
        // current date in the question must not crowd out the distinctive content phrase.
        const std::uint32_t df_limit = std::max<std::uint32_t>(4U, blocks / 512U);
        for (auto& t : terms) {
            t.weight = t.df > df_limit
                           ? 0.0
                           : std::log((double(blocks) + 1.0) / (double(t.df) + 1.0));
        }
        // A page is ranked by its three strongest matching bigrams: a boilerplate date header
        // that matches many weak bigrams cannot drown the one phrase the question shares with
        // the page that holds the answer.
        std::vector<double> score(blocks, 0.0);
        double best = 0.0;
        for (std::uint32_t b = 0; b < blocks; ++b) {
            double top[3] = {0.0, 0.0, 0.0};
            for (const auto t : hits[b]) {
                const double w = terms[t].weight;
                if (w > top[0]) { top[2] = top[1]; top[1] = top[0]; top[0] = w; }
                else if (w > top[1]) { top[2] = top[1]; top[1] = w; }
                else if (w > top[2]) { top[2] = w; }
            }
            score[b] = top[0] + top[1] + top[2];
            best = std::max(best, score[b]);
        }
        const std::uint32_t sink = std::min<std::uint32_t>(kvmem_options.sink_blocks(), pages);
        const std::uint32_t recent =
            std::min<std::uint32_t>(kvmem_options.recent_blocks(), pages - sink);
        const std::uint32_t recent_begin = pages - recent;
        const std::uint32_t cap =
            std::min<std::uint32_t>(96U, std::max<std::uint32_t>(16U, budget / 6U));
        std::vector<std::uint8_t> used(blocks, 0);
        const auto add_page = [&](std::uint32_t p) {
            if (p >= blocks || p < sink || p >= recent_begin || used[p] ||
                window.lexical_pages.size() >= cap) {
                return;
            }
            used[p] = 1;
            window.lexical_pages.push_back(p);
        };
        if (best > 0.0) {
            std::vector<std::uint32_t> hits_ranked;
            for (std::uint32_t b = 0; b < blocks; ++b) {
                if (b < sink || b >= recent_begin || !(score[b] > 0.0)) { continue; }
                hits_ranked.push_back(b);
            }
            std::sort(hits_ranked.begin(), hits_ranked.end(), [&](std::uint32_t a, std::uint32_t b) {
                return score[a] != score[b] ? score[a] > score[b] : a < b;
            });
            if (hits_ranked.size() > 24) { hits_ranked.resize(24); }
            // Keep the matching pages themselves first, then give the best few hits their whole
            // session-width neighbourhood before spending what is left on the other hits.
            for (const std::uint32_t p : hits_ranked) { add_page(p); }
            const std::size_t wide_hits = std::min<std::size_t>(hits_ranked.size(), 2);
            for (std::size_t hi = 0; hi < wide_hits && window.lexical_pages.size() < cap; ++hi) {
                const std::uint32_t p = hits_ranked[hi];
                for (std::uint32_t dist = 1; dist <= 17 && window.lexical_pages.size() < cap; ++dist) {
                    if (p >= dist) { add_page(p - dist); }
                    if (p + dist < blocks) { add_page(p + dist); }
                }
            }
            const std::size_t expanded_hits = std::min<std::size_t>(hits_ranked.size(), 8);
            for (std::size_t hi = wide_hits;
                 hi < expanded_hits && window.lexical_pages.size() < cap; ++hi) {
                const std::uint32_t p = hits_ranked[hi];
                for (std::uint32_t dist = 1; dist <= 6 && window.lexical_pages.size() < cap; ++dist) {
                    if (p >= dist) { add_page(p - dist); }
                    if (p + dist < blocks) { add_page(p + dist); }
                }
            }
            for (std::uint32_t dist = 1; dist <= 6 && window.lexical_pages.size() < cap; ++dist) {
                for (std::size_t hi = expanded_hits; hi < hits_ranked.size(); ++hi) {
                    if (window.lexical_pages.size() >= cap) { break; }
                    const std::uint32_t p = hits_ranked[hi];
                    if (p >= dist) { add_page(p - dist); }
                    if (p + dist < blocks) { add_page(p + dist); }
                }
            }
        }
        // Rare unigram fallback: a short question can miss the answer page through bigrams alone
        // while a rare content word still identifies it ("What degree did I graduate with?" versus
        // "a degree in Business Administration"). Only tokens occurring in a few history pages
        // qualify; their pages and immediate neighbours join the lexical set in a small supplement.
        {
            std::unordered_map<std::uint32_t, std::uint32_t> query_index;
            for (std::size_t i = qb; i < qe; ++i) {
                const auto id = token_id(i);
                if (query_index.find(id) == query_index.end()) {
                    query_index.emplace(id, std::uint32_t(query_index.size()));
                }
            }
            std::vector<std::uint32_t> df(query_index.size(), 0);
            for (std::uint32_t b = 0; b < blocks; ++b) {
                const std::size_t begin = std::size_t(b) * page_tokens;
                const std::size_t end = begin + page_tokens;
                std::vector<std::uint32_t> matched;
                for (std::size_t i = begin; i < end; ++i) {
                    const auto g = query_index.find(token_id(i));
                    if (g != query_index.end()) { matched.push_back(g->second); }
                }
                if (matched.empty()) { continue; }
                std::sort(matched.begin(), matched.end());
                matched.erase(std::unique(matched.begin(), matched.end()), matched.end());
                for (const auto idx : matched) { ++df[idx]; }
            }
            const std::uint32_t rare_df_limit =
                std::max<std::uint32_t>(6U, blocks / 1024U);
            std::vector<double> weight(query_index.size(), 0.0);
            bool any_rare = false;
            for (std::size_t i = 0; i < df.size(); ++i) {
                if (df[i] > 0 && df[i] <= rare_df_limit) {
                    weight[i] = std::log((double(blocks) + 1.0) / (double(df[i]) + 1.0));
                    any_rare = true;
                }
            }
            if (any_rare) {
                std::vector<std::pair<double, std::uint32_t>> rare_hits;
                for (std::uint32_t b = 0; b < blocks; ++b) {
                    if (b < sink || b >= recent_begin) { continue; }
                    const std::size_t begin = std::size_t(b) * page_tokens;
                    const std::size_t end = begin + page_tokens;
                    std::vector<std::uint32_t> matched;
                    for (std::size_t i = begin; i < end; ++i) {
                        const auto g = query_index.find(token_id(i));
                        if (g != query_index.end()) { matched.push_back(g->second); }
                    }
                    if (matched.empty()) { continue; }
                    std::sort(matched.begin(), matched.end());
                    matched.erase(std::unique(matched.begin(), matched.end()), matched.end());
                    double s = 0.0;
                    for (const auto idx : matched) { s += weight[idx]; }
                    if (s > 0.0) { rare_hits.emplace_back(s, b); }
                }
                std::sort(rare_hits.begin(), rare_hits.end(), [](const auto& a, const auto& b) {
                    return a.first != b.first ? a.first > b.first : a.second < b.second;
                });
                const std::size_t rare_cap = window.lexical_pages.size() + 32U;
                std::vector<std::uint8_t> rare_used(blocks, 0);
                const auto add_rare = [&](std::uint32_t p) {
                    if (p >= blocks || p < sink || p >= recent_begin || rare_used[p] ||
                        window.lexical_pages.size() >= rare_cap ||
                        std::find(window.lexical_pages.begin(), window.lexical_pages.end(), p) !=
                            window.lexical_pages.end()) {
                        return;
                    }
                    rare_used[p] = 1;
                    window.lexical_pages.push_back(p);
                };
                const std::size_t matched_pages = std::min<std::size_t>(rare_hits.size(), 24);
                for (std::size_t i = 0; i < matched_pages; ++i) {
                    add_rare(rare_hits[i].second);
                }
                for (std::size_t i = 0; i < matched_pages && window.lexical_pages.size() < rare_cap;
                     ++i) {
                    const auto p = rare_hits[i].second;
                    if (p >= 1) { add_rare(p - 1); }
                    if (p + 1 < blocks) { add_rare(p + 1); }
                }
            }
        }
        if (const char* audit = std::getenv("KVMEM_AUDIT_PAGES");
            audit && audit[0] == '1' && !window.lexical_pages.empty()) {
            std::fprintf(stderr, "KVMEM_LEXICAL pages=%zu best=%.3f first=%u blocks=%u\n",
                         window.lexical_pages.size(), best, window.lexical_pages.front(), blocks);
        }
    } catch (...) {
        sequence.window.lexical_pages.clear();
    }
}

bool ProgramImpl::prepare_memory_append(SequenceState& sequence, std::uint32_t begin,
                                       std::uint32_t end, bool allow_pending) {
    if (!memory_io || begin == end) return true;
    auto& window = sequence.window;
    if (window.pending_append) {
        auto& preparation = *window.pending_append;
        if (!preparation.ticket.ready()) {
            if (allow_pending) return false;
            preparation.ticket.wait();
        }
        preparation.ticket.wait();
        auto& work = *preparation.work;
        for (std::size_t i = 0; i < work.ids.size(); ++i) {
            auto& destination = window.archive.at(work.ids[i]);
            if (!destination) window.payload_bytes += work.records[i].size();
            destination = std::move(work.records[i]);
        }
        window.pending_append.reset();
    }
    const auto count = kv_pages_for_tokens(end);
    if (window.archive.size() < count) window.archive.resize(count);
    if (window.host_versions.size() < count) window.host_versions.resize(count);
    std::shared_ptr<KvmemAppendPreparation::Work> work;
    for (auto id = begin / page_tokens; id < count; ++id) {
        const auto& record = window.archive[id];
        if (record.mutable_resident()) continue;
        if (!work) work = std::make_shared<KvmemAppendPreparation::Work>();
        work->ids.push_back(id);
        work->sources.push_back(record ? record.source() : kvmem::HostKvSource{});
    }
    if (!work) return true;
    const auto layout = plan_host_kv_page_layout(text_kv_pages->physical_pool().geometry());
    const auto stride = layout.page_stride + (backend_kv_pages
        ? plan_host_kv_page_layout(backend_kv_pages->physical_pool().geometry()).page_stride : 0);
    work->records.resize(work->ids.size());
    auto preparation = std::make_unique<KvmemAppendPreparation>();
    preparation->work = work;
    preparation->ticket = memory_io->submit(work->ids.size() * stride,
        [work, storage = memory_payload_storage, stride]() mutable {
            for (std::size_t i = 0; i < work->ids.size(); ++i) {
                auto& destination = work->records[i];
                destination = storage.allocate(stride);
                if (work->sources[i]) work->sources[i].read(0, destination.writable_data(), stride);
            }
            work->sources.clear();
        });
    window.pending_append = std::move(preparation);
    if (allow_pending) return false;
    return prepare_memory_append(sequence, begin, end, false);
}

bool ProgramImpl::prepare_window(SequenceState& sequence, std::uint32_t begin, std::uint32_t end,
                                  bool force_selection, bool allow_pending,
                                  kvmem::SelectionReason reason) {
    if (!kvmem_window_tokens) { return true; }
    if (!sequence.kv || begin != sequence.text_kv_valid || end < begin || end > capacity ||
        end - begin > kvmem_options.reserve_tokens) {
        throw std::logic_error("KVMem append exceeds logical frontier or reserve");
    }
    auto& pending = sequence.window.pending_window;
    if (pending) {
        if (sequence.window.pending_window_begin != begin ||
            (end > sequence.window.pending_window_end && sequence.window.pending_window_end != begin))
            throw std::logic_error("KVMem pending window no longer matches its request boundary");
        for (;;) {
            const auto epoch = memory_io->completion_epoch();
            kvmem::MemoryPhase phase;
            try {
                phase = pending->advance();
            } catch (const kvmem::MemoryError&) {
                // The shared I/O queue is full: drain the in-flight spills, then retry.
                memory_io->wait_for_completion(memory_io->completion_epoch(),
                                               std::chrono::milliseconds(5));
                continue;
            }
            if (phase == kvmem::MemoryPhase::Ready) break;
            if (phase == kvmem::MemoryPhase::Spilling) {
                if (allow_pending) { sequence.window.pending_io_epoch = epoch; return false; }
                memory_io->wait_for_completion(epoch, std::chrono::milliseconds(1));
            }
        }
        pending->publish();
        pending.reset();
        force_selection = false;
    }
    if (end == begin && !force_selection) { return true; }
    // Reference alignment: an admitted query replay is bounded to fit the device view
    // by query_replay_plan. A Pressure reselection inside the replay would evict the
    // retrieved set before the answer is generated; fail loudly instead of degrading.
    if (sequence.window.query_replay_active && !force_selection &&
        compact_position(sequence, end) > kvmem_window_tokens) {
        throw std::logic_error("bounded Query replay cannot execute Pressure");
    }
    if (force_selection || compact_position(sequence, end) > kvmem_window_tokens) {
        // A reselection replaces the selected blocks; only the trailing recent pages are
        // guaranteed to stay. Raise the masked-draft floor to that trailing continuous segment
        // so the ring stops reading features of blocks that were swapped out. The retained
        // segment can never exceed the selected-history budget: a DSpine 8192-token sliding
        // window is a capability, not a promise that KVMem keeps 8192 tokens when
        // --kvmem-budget is smaller. Without this clamp the floor stays at 0 and draft
        // attention reads cyclic slots whose pages were evicted.
        const auto count = kv_pages_for_tokens(begin);
        const auto keep = std::min(count, kvmem_options.selected_tokens / page_tokens);
        const std::uint64_t retention_tokens = static_cast<std::uint64_t>(keep) * page_tokens;
        const std::uint64_t recent_tokens = std::min<std::uint64_t>(
            std::max<std::uint64_t>(
                static_cast<std::uint64_t>(kvmem_options.recent_blocks()) * page_tokens,
                masked_draft_ring_capacity()),
            std::max<std::uint64_t>(retention_tokens, page_tokens));
        sequence.dflash_context_floor =
            end > recent_tokens ? static_cast<std::uint32_t>(end - recent_tokens) : 0U;
        clamp_masked_draft_floor(sequence);
        auto backend = std::make_shared<WindowMemoryBackend>(*this, sequence, end);
        auto& state = sequence.window;
        std::vector<std::uint64_t> mandatory;
        if (count == 0) {
            mandatory.push_back(0);
        } else {
            if (kvmem_options.keep && !state.keep_sink_pages.empty()) {
                for (const auto id : state.keep_sink_pages) {
                    if (id < count && mandatory.size() < keep) mandatory.push_back(id);
                }
            } else {
                const auto sink_keep = std::min({kvmem_options.sink_blocks(), count, keep});
                for (std::uint32_t id = 0; id < sink_keep; ++id) mandatory.push_back(id);
            }
            for (const auto id : state.media_pages) {
                if (id < count && mandatory.size() < keep) mandatory.push_back(id);
            }
            std::sort(mandatory.begin(), mandatory.end());
            mandatory.erase(std::unique(mandatory.begin(), mandatory.end()), mandatory.end());
            const auto room = keep > mandatory.size()
                                  ? static_cast<std::uint32_t>(keep - mandatory.size())
                                  : 0U;
            // A masked drafter conditions on the target's trailing sliding window; those pages
            // must stay resident, or the draft reads features the reselection evicted and its
            // acceptance collapses (and a stale ring corrupts the verified continuation).
            std::uint32_t ring_pages = 0, ring_tokens = 0;
            if (is_masked_draft_backend(speculative_backend)) {
                const auto& draft = parameters.model.config().draft;
                ring_tokens = draft ? draft->sliding_window.value_or(0U) : 0U;
                ring_pages = static_cast<std::uint32_t>(
                    (static_cast<std::uint64_t>(ring_tokens) + page_tokens - 1U) / page_tokens);
            }
            const auto recent_keep = std::min(
                {std::max(kvmem_options.recent_blocks(), ring_pages), count, room});
            for (std::uint32_t i = 0; i < recent_keep; ++i) mandatory.push_back(count - 1 - i);
            std::sort(mandatory.begin(), mandatory.end());
            mandatory.erase(std::unique(mandatory.begin(), mandatory.end()), mandatory.end());
            if (kvmem_options.keep) {
                // Structural pins share the mandatory set but stop at 70% of the budget so the
                // retrieval/LRU tail still has room. System and tool pages keep their head;
                // the task query keeps its newest tail.
                const std::uint32_t structural_cap = keep * 70U / 100U;
                const auto add_keep = [&](const std::vector<std::uint32_t>& source, bool newest) {
                    std::vector<std::uint64_t> pages;
                    for (const auto id : source) {
                        if (id < count) pages.push_back(id);
                    }
                    std::sort(pages.begin(), pages.end());
                    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
                    const auto room = std::min(
                        keep > mandatory.size()
                            ? static_cast<std::uint32_t>(keep - mandatory.size()) : 0U,
                        structural_cap > mandatory.size()
                            ? static_cast<std::uint32_t>(structural_cap - mandatory.size()) : 0U);
                    if (pages.size() > room) {
                        if (newest) {
                            pages.erase(pages.begin(),
                                        pages.end() - static_cast<std::ptrdiff_t>(room));
                        } else {
                            pages.resize(room);
                        }
                    }
                    mandatory.insert(mandatory.end(), pages.begin(), pages.end());
                    std::sort(mandatory.begin(), mandatory.end());
                    mandatory.erase(std::unique(mandatory.begin(), mandatory.end()),
                                    mandatory.end());
                };
                add_keep(state.keep_system_pages, false);
                add_keep(state.keep_tool_pages, false);
                add_keep(state.keep_task_pages, true);
                add_keep(state.keep_brief_pages, false);
            }
        }
        std::sort(mandatory.begin(), mandatory.end());
        mandatory.erase(std::unique(mandatory.begin(), mandatory.end()), mandatory.end());
        // Hybrid lexical recall joins the mandatory set after the structural pins, within
        // the selection budget: sink/recent and keep pages always come first.
        if (!state.lexical_pages.empty()) {
            for (const auto page : state.lexical_pages) {
                if (mandatory.size() >= keep) { break; }
                if (page >= count) { continue; }
                const auto id = static_cast<std::uint64_t>(page);
                if (std::find(mandatory.begin(), mandatory.end(), id) != mandatory.end()) {
                    continue;
                }
                mandatory.push_back(id);
            }
            std::sort(mandatory.begin(), mandatory.end());
            mandatory.erase(std::unique(mandatory.begin(), mandatory.end()), mandatory.end());
        }
        std::vector<std::uint64_t> selected;
        const bool query_complete = state.query_tokens != 0 &&
            (state.query_replayed || begin >= state.query_end) &&
            state.query_tokens == state.query_end - state.query_begin;
        if (reason == kvmem::SelectionReason::Query && query_complete) {
            if (!state.selector || state.statistics_frontier != begin ||
                state.selector->total_tokens() != begin) {
                throw std::logic_error("KVMem retrieval index does not match the evaluated prefix");
            }
            if (state.query_selected.empty()) {
                throw std::logic_error("Query selection must be admitted before native restore");
            }
            // Reference alignment: the rewind admitted this retrieval set with the
            // complete first-pass statistics before the checkpoint restore truncated
            // them. Consume it verbatim instead of re-ranking against the truncated
            // post-restore index.
            selected.assign(state.query_selected.begin(), state.query_selected.end());
            mandatory.assign(state.query_required.begin(), state.query_required.end());
            if (kvmem_options.verify_transfers) {
                std::size_t cold = 0;
                for (auto id : selected) {
                    const auto id32 = static_cast<std::uint32_t>(id);
                    if (std::find(state.pages.begin(), state.pages.end(), id32) == state.pages.end()) ++cold;
                }
                std::fprintf(stderr, "KVMEM_RETRIEVAL logical=%u query_tokens=%u cold=%zu selected=",
                    begin, state.query_tokens, cold);
                for (std::size_t i = 0; i < selected.size(); ++i) {
                    std::fprintf(stderr, "%s%llu", i ? "," : "",
                                 static_cast<unsigned long long>(selected[i]));
                }
                std::fprintf(stderr, "\n");
            }
        } else if (query_complete) {
            if (!state.selector || state.statistics_frontier != begin ||
                state.selector->total_tokens() != begin) {
                throw std::logic_error("KVMem retrieval index does not match the evaluated prefix");
            }
            const auto& config = parameters.model.config().text;
            std::vector<std::uint32_t> counts(config.full_attention_layers, state.query_tokens);
            const auto aggregation = kvmem_options.score_agg_max
                                         ? kvmem::GqaScoreAggregation::Max
                                         : kvmem::GqaScoreAggregation::Mean;
            std::vector<double> scores;
            if (kvmem_options.query_meanq_cosine) {
                scores = kvmem::mean_key_retrieval_scores(
                    *state.statistics, count,
                    {state.query_sum.data(), counts.data(), config.full_attention_layers,
                     config.attention->head_dim, config.attention->num_attention_heads,
                     config.attention->num_key_value_heads, aggregation});
            } else {
                std::vector<const float*> layers;
                layers.reserve(state.query_rows.size());
                for (const auto& rows : state.query_rows) { layers.push_back(rows.data()); }
                if (layers.size() != config.full_attention_layers) {
                    throw std::logic_error("KVMem Query rows do not cover the attention layers");
                }
                const kvmem::PageQueryView query{
                    nullptr, counts.data(), config.full_attention_layers, state.query_tokens,
                    config.attention->num_attention_heads, config.attention->num_key_value_heads,
                    config.attention->head_dim, layers.data()};
                if (!memory_query_scorer) {
                    throw std::logic_error("KVMem page-softmax scorer has no workspace");
                }
                const std::vector<std::uint32_t> fixed(mandatory.begin(), mandatory.end());
                const auto frame = kvmem::query_score_frame(
                    begin, 64, static_cast<std::uint32_t>(keep), kvmem_options.sink_blocks(),
                    kvmem_options.recent_blocks(), fixed);
                scores = memory_query_scorer->score(*state.statistics, query, frame, aggregation);
                if (kvmem_options.graph_alpha > 0 && state.graph.accepted_through ==
                                                        frame.accepted_through) {
                    scores = kvmem::propagate_query_scores(
                        scores, frame, state.graph, kvmem_options.graph_alpha);
                }
            }
            smooth_page_scores(scores);
            state.selector->set_retrieval_scores(scores);
            if (kvmem_options.verify_transfers) {
                std::vector<std::uint32_t> order(scores.size());
                for (std::uint32_t i = 0; i < order.size(); ++i) order[i] = i;
                std::partial_sort(order.begin(), order.begin() + std::min<std::size_t>(8, order.size()),
                                  order.end(), [&](std::uint32_t a, std::uint32_t b) {
                                      return scores[a] > scores[b];
                                  });
                std::fprintf(stderr, "KVMEM_QUERY rows=%zu tokens=%u layers=%zu scores=%zu top=",
                             state.query_rows.size(), state.query_tokens,
                             config.full_attention_layers, scores.size());
                for (std::size_t i = 0; i < std::min<std::size_t>(8, order.size()); ++i) {
                    std::fprintf(stderr, "%s%u:%.4f", i ? "," : "", order[i], scores[order[i]]);
                }
                std::fprintf(stderr, "\n");
            }
            const std::vector<std::uint32_t> required(mandatory.begin(), mandatory.end());
            // Select by the query's retrieval score directly. The library's top-k helper
            // applies its own recent-window policy, which can spend the whole budget on the
            // suffix before any scored block is considered; KVMem's contract here is that the
            // query ranks every historical page.
            std::vector<std::uint32_t> ids;
            ids.reserve(std::min<std::size_t>(keep, count));
            for (const std::uint32_t id : required) {
                if (id < count && std::find(ids.begin(), ids.end(), id) == ids.end()) {
                    ids.push_back(id);
                }
            }
            std::vector<std::uint32_t> order(count);
            for (std::uint32_t id = 0; id < count; ++id) order[id] = id;
            std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
                const auto sa = state.selector->selection_score(a);
                const auto sb = state.selector->selection_score(b);
                return sa != sb ? sa > sb : a > b;
            });
            for (const std::uint32_t id : order) {
                if (ids.size() >= keep) break;
                if (std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
            }
            std::sort(ids.begin(), ids.end());
            selected.assign(ids.begin(), ids.end());
            if (kvmem_options.verify_transfers) {
                std::size_t cold = 0;
                for (auto id : ids) {
                    if (std::find(state.pages.begin(), state.pages.end(), id) == state.pages.end()) ++cold;
                }
                std::fprintf(stderr, "KVMEM_RETRIEVAL logical=%u query_tokens=%u cold=%zu selected=",
                    begin, state.query_tokens, cold);
                for (std::size_t i = 0; i < ids.size(); ++i) std::fprintf(stderr, "%s%u", i ? "," : "", ids[i]);
                std::fprintf(stderr, "\n");
            }
        } else {
            // Pressure keeps the pages the conversation actually attended (plus the structural
            // pins) instead of pure recency: the recurrent state carried into the query
            // boundary then reflects the conversation's own attention flow, which is what lets
            // the replayed query find the turns that discussed its subject.
            std::vector<std::uint32_t> candidates;
            std::vector<std::uint64_t> starts;
            candidates.reserve(state.pages.size());
            starts.reserve(state.pages.size());
            for (const auto id : state.pages) {
                if (id < count) {
                    candidates.push_back(id);
                    starts.push_back(static_cast<std::uint64_t>(id) * page_tokens);
                }
            }
            const std::vector<std::uint32_t> required(mandatory.begin(), mandatory.end());
            const auto pressure_scores = state.feedback.pressure_scores(starts);
            const auto ids = kvmem::pressure_selection(
                candidates, pressure_scores, required, static_cast<std::uint32_t>(keep));
            selected.assign(ids.begin(), ids.end());
        }
        const kvmem::MemoryBudget budget{kvmem_options.selected_tokens, kvmem_options.reserve_tokens,
            kvmem_window_tokens, memory_retained_budget};
        if (memory_io && kvmem_options.disk_bytes) {
            auto session = std::make_unique<kvmem::MemorySession>(backend);
            session->prepare(backend->stamp(), selected, mandatory, budget);
            sequence.window.pending_window_begin = begin;
            sequence.window.pending_window_end = end;
            pending = std::move(session);
            return prepare_window(sequence, begin, end, false, allow_pending, reason);
        }
        kvmem::MemorySession session(backend);
        session.prepare(backend->stamp(), selected, mandatory, budget);
        while (session.advance() != kvmem::MemoryPhase::Ready) {}
        session.publish();
    }
    // Any host allocation/promotion that might spill belongs to the I/O job.
    // Checkpoint capture after this chunk only writes already-resident buffers.
    if (!prepare_memory_append(sequence, begin, end, allow_pending)) return false;
    ensure_sequence_kv_mapped(sequence, end,
                              (backend_kv_pages && sequence.kv->backend) ? end : 0);
    const auto mapped = kv_pages_for_tokens(compact_position(sequence, end));
    while (sequence.window.pages.size() < mapped) {
        const auto slot = static_cast<std::uint32_t>(sequence.window.pages.size());
        sequence.window.pages.push_back(slot + sequence.window.removed_tokens / page_tokens);
    }
    if (text_kv_pages->physical_pool().allocated_pages() >
        static_cast<std::uint64_t>(max_concurrency) * kvmem_window_tokens / page_tokens) {
        throw std::logic_error("KVMem exceeded its native physical page budget");
    }
    return true;
}
bool ProgramImpl::memory_pending(SequenceHandle handle) const noexcept {
    if (!memory_io || !valid_sequence(handle)) return false;
    const auto& window = active_sequence(ContractAccess::lane(handle).value).window;
    if (window.pending_append && !window.pending_append->ticket.ready()) return true;
    return window.pending_window && window.pending_io_epoch == memory_io->completion_epoch() &&
        memory_io->pending_jobs() != 0;
}

bool ProgramImpl::prepare_decode_memory(SequenceHandle handle) {
    if (!memory_io) return true;
    if (!valid_sequence(handle)) throw std::logic_error("KVMem decode preparation has a stale sequence");
    if (memory_pending(handle)) return false;
    auto& sequence = active_sequence(ContractAccess::lane(handle).value);
    const auto append =
        speculative_backend == SpeculativeBackend::SoloSpec
            ? draft_window + 1U
            : (backend_kv_pages ? std::max(draft_window, ngram_draft_window) + draft_window : 1U);
    // Host-only KVMem waits inline: a pending background append must not return the decode
    // row to the Engine, whose idle wait is a full timer tick. The SSD tier still overlaps.
    return prepare_window(sequence, sequence.execution_frontier,
        std::min(capacity, sequence.execution_frontier + append), false,
        kvmem_options.disk_bytes != 0, kvmem::SelectionReason::DecodePressure);
}
std::uint32_t ProgramImpl::memory_control_chunk() const noexcept {
    return memory_io ? std::min(prefill_chunk, kvmem_options.reserve_tokens) : UINT32_MAX;
}
bool ProgramImpl::prepare_control_memory(SequenceHandle handle, std::uint32_t tokens) {
    if (!memory_io) return true;
    if (!valid_sequence(handle)) throw std::logic_error("KVMem control preparation has a stale sequence");
    if (memory_pending(handle)) return false;
    auto& sequence = active_sequence(ContractAccess::lane(handle).value);
    return prepare_window(sequence, sequence.execution_frontier,
                          sequence.execution_frontier + tokens, false,
                          kvmem_options.disk_bytes != 0,
                          kvmem::SelectionReason::DecodePressure);
}
bool ProgramImpl::cancel_memory_ready(SequenceHandle handle) noexcept {
    if (!memory_io || !valid_sequence(handle)) return true;
    auto& window = active_sequence(ContractAccess::lane(handle).value).window;
    if (window.pending_append) window.pending_append->ticket.cancel();
    window.pending_window_io.cancel();
    // Keep the sequence parked while an already-started CPU task drains.
    // Other lanes remain runnable; abort will only encounter ready tickets.
    return (!window.pending_append || window.pending_append->ticket.ready()) &&
           window.pending_window_io.ready();
}
// Capture uses the same complete-before-publish Host spill as a working-set
// transfer, but stops before any destructive restore. Native device ownership
// and attention view remain unchanged.
void ProgramImpl::archive_memory_window(SequenceState& sequence) {
    WindowMemoryBackend backend(*this, sequence, sequence.text_kv_valid);
    const auto snapshot = backend.snapshot();
    kvmem::WorkingSetPlan plan;
    plan.expected = snapshot.stamp;
    for (auto id : snapshot.resident) {
        const auto& block = snapshot.blocks.at(static_cast<std::size_t>(id));
        plan.next.blocks.push_back({block.block, plan.next.visible_tokens});
        plan.next.visible_tokens += block.block.valid_tokens;
    }
    WindowMemoryTransfer spill(backend, plan, false);
    try {
        spill.start_spill();
    } catch (...) {
        (void)spill.abort();
        throw;
    }
}

bool ProgramImpl::memory_query_probe(const SequenceState& sequence, std::uint32_t prompt_tokens) const {
    const auto& window = sequence.window;
    const auto workspace =
        backend_kv_pages
            ? std::max(draft_window, ngram_draft_window) + draft_window
            : (speculative_backend == SpeculativeBackend::SoloSpec ? draft_window + 1U : 0U);
    const auto admission = kvmem::query_replay_plan(
        {window.query_begin, window.query_end}, window.query_begin, prompt_tokens,
        kvmem_options.query_replay_max_tokens, page_tokens,
        std::min<std::uint64_t>(kv_pages_for_tokens(window.query_begin),
                                kvmem_options.selected_tokens / page_tokens),
        kvmem_window_tokens / page_tokens, workspace);
    // A small logical prompt is not proof of a complete native view: an earlier
    // draft workspace can already have caused Pressure below B+R.
    const bool needs_recall = window.removed_tokens != 0 ||
        std::uint64_t(prompt_tokens) + workspace > kvmem_window_tokens;
    return kvmem_window_tokens && needs_recall &&
        window.query_begin > 0 && !window.query_replayed && admission.admitted;
}

std::uint32_t ProgramImpl::memory_checkpoint_frontier(const SequenceState& sequence,
    std::uint32_t prompt_tokens, bool allow_reuse) const {
    if (memory_query_probe(sequence, prompt_tokens)) return sequence.window.query_begin;
    // Leave one suffix token to evaluate and sample normally, including the MTP
    // boundary row rebuilt on restore. No query probe/replay is needed in this path.
    if (kvmem_window_tokens && allow_reuse && prompt_tokens > 1 &&
        prompt_tokens <= kvmem_window_tokens) return prompt_tokens - 1;
    return 0;
}

void ProgramImpl::capture_memory_prefix(SequenceState& sequence, std::uint32_t chunk_tokens) {
    auto& window = sequence.window;
    if (!chunk_tokens || (window.prefix_checkpoint &&
        window.prefix_checkpoint->prefix.size() >= sequence.text_kv_valid)) {
        throw std::logic_error("KVMem prefix checkpoint is not at an uncaptured evaluated boundary");
    }
    copy_tail(sequence, prefill_hidden.slice(1, static_cast<std::int32_t>(chunk_tokens) - 1, 1));
    window.prefix_checkpoint = capture_memory_checkpoint(sequence);
    // Baseline for the replay's unchanged-view check: a selection whose planned page
    // view equals the resident one, with no swaps in between, would change nothing.
    window.query_probe_swaps = window.swaps;
}

std::unique_ptr<KvmemPrefixCheckpoint> ProgramImpl::capture_memory_checkpoint(SequenceState& sequence) {
    auto& window = sequence.window;
    auto checkpoint = std::make_unique<KvmemPrefixCheckpoint>();
    const auto frontier = sequence.text_kv_valid;
    // Reference alignment: the graph must have accepted exactly this frontier. A lagging
    // graph would restore with a stale accepted prefix and break the query scorer's
    // exact-prefix propagation condition at rewind time.
    if (!frontier || frontier > sequence.ledger.size() || frontier != window.statistics_frontier ||
        window.graph.accepted_through != frontier || !sequence.tail_hidden_valid ||
        sequence.state.fork_pending ||
        (backend_kv_pages && sequence.mtp_kv_valid != frontier)) {
        throw std::logic_error("KVMem checkpoint is not a complete committed boundary");
    }
    checkpoint->prefix.assign(sequence.ledger.begin(), sequence.ledger.begin() + frontier);
    checkpoint->prefix_identity = sequence.prefix_identity;
    checkpoint->prefix_identity.truncate(frontier);
    checkpoint->mean_tail = window.statistics->mean_checkpoint(frontier);
    checkpoint->history = window.selector->retrieval_checkpoint();
    checkpoint->graph   = window.graph;
    checkpoint->feedback = window.feedback.snapshot();
    checkpoint->attention_scope = window.attention_scope;
    const auto bytes = state_images->host_layout().image_bytes;
    checkpoint->state = std::make_unique<PinnedHostBuffer>(bytes);
    std::memset(checkpoint->state->data(), 0, bytes);
    archive_memory_window(sequence);
    WindowMemoryBackend backend(*this, sequence, frontier);
    const auto descriptor = backend.descriptor();
    checkpoint->identity = {descriptor.identity, descriptor.layout, backend.stamp()};
    checkpoint->resident_pages = backend.snapshot().resident;
    std::array<std::byte*, 1> host{static_cast<std::byte*>(checkpoint->state->data())};
    state_images->copy_to_host_segments(state_store->physical_slot(sequence.state.write),
        host, bytes, compute_streams);
    device.synchronize();
    if (kvmem_options.verify_transfers) {
        std::fprintf(stderr, "KVMEM_PREFIX_CHECKPOINT frontier=%u state_bytes=%zu\n", frontier, bytes);
    }
    return checkpoint;
}

std::unique_ptr<KvmemPrefixCheckpoint>& ProgramImpl::memory_checkpoint_slot(KvmemWindowState& window,
                                                                          KvmemCheckpointKind kind) {
    switch (kind) {
    case KvmemCheckpointKind::Base: return window.prefix_checkpoint;
    case KvmemCheckpointKind::Endpoint: return window.endpoint_checkpoint;
    case KvmemCheckpointKind::InputFallback: return window.input_checkpoint;
    case KvmemCheckpointKind::Reconstruction: return window.reconstruction_checkpoint;
    }
    throw std::logic_error("invalid KVMem checkpoint kind");
}

const KvmemPrefixCheckpoint* ProgramImpl::memory_checkpoint(const KvmemWindowState& window,
                                                           KvmemCheckpointKind kind) const {
    switch (kind) {
    case KvmemCheckpointKind::Base: return window.prefix_checkpoint.get();
    case KvmemCheckpointKind::Endpoint: return window.endpoint_checkpoint.get();
    case KvmemCheckpointKind::InputFallback: return window.input_checkpoint.get();
    case KvmemCheckpointKind::Reconstruction: return window.reconstruction_checkpoint.get();
    }
    return nullptr;
}

void ProgramImpl::capture_memory_endpoint(SequenceState& sequence, const RequestControl& request) noexcept {
    if (!kvmem_window_tokens || !request.allow_memory_reuse || !sequence.window.statistics ||
        request.lifecycle != Lifecycle::Finishable) {
        return;
    }
    const auto frontier = sequence.execution_frontier;
    if (sequence.text_kv_valid != frontier || !sequence.tail_hidden_valid ||
        sequence.state.fork_pending || (backend_kv_pages && sequence.mtp_kv_valid != frontier)) {
        return;
    }
    for (const auto kind : kKvmemCheckpointKinds)
        if (const auto* checkpoint = memory_checkpoint(sequence.window, kind);
            checkpoint && checkpoint->prefix.size() == frontier) {
            return;
        }
    try {
        const auto started = Clock::now();
        sequence.window.endpoint_checkpoint = capture_memory_checkpoint(sequence);
        if (kvmem_options.verify_transfers)
            std::fprintf(stderr, "KVMEM_ENDPOINT frontier=%u committed=1 capture_ms=%.3f\n", frontier,
                std::chrono::duration<double, std::milli>(Clock::now() - started).count());
    } catch (const std::exception& error) {
        std::fprintf(stderr, "KVMEM_ENDPOINT capture skipped: %s\n", error.what());
    }
}

bool ProgramImpl::memory_same_query(const KvmemWindowState& window, const PreparedPromptData& prompt,
                                    std::uint32_t frontier) const {
    if (!prompt.memory_query || !window.query_tokens ||
        window.query_tokens != window.query_end - window.query_begin || frontier < window.query_end) return false;
    const auto& query = *prompt.memory_query;
    // The caller's exact checkpoint match proves all tokens/positions through this range.
    return query.begin == window.query_begin && query.count == window.query_tokens;
}

void ProgramImpl::capture_memory_rewrite(SequenceState& sequence, KvmemCheckpointKind kind) noexcept {
    auto& window = sequence.window;
    const auto* purpose = kind == KvmemCheckpointKind::InputFallback ? "input" : "reconstruction";
    try {
        if (kind != KvmemCheckpointKind::InputFallback && kind != KvmemCheckpointKind::Reconstruction)
            throw std::logic_error("invalid KVMem rewrite checkpoint purpose");
        if (!window.prefix_checkpoint || window.prefix_checkpoint->prefix.size() != sequence.text_kv_valid)
            memory_checkpoint_slot(window, kind) = capture_memory_checkpoint(sequence);
        if (kvmem_options.verify_transfers)
            std::fprintf(stderr, "KVMEM_REWRITE purpose=%s frontier=%u canonical=1\n",
                         purpose, sequence.text_kv_valid);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "KVMEM_REWRITE purpose=%s capture skipped: %s\n", purpose, error.what());
    }
    if (kind == KvmemCheckpointKind::Reconstruction) window.reconstruction_frontier = 0;
}

void ProgramImpl::capture_memory_reconstruction_if_ready(SequenceState& sequence) {
    auto& window = sequence.window;
    if (window.reconstruction_frontier < sequence.text_kv_valid) window.reconstruction_frontier = 0;
    if (!kvmem_window_tokens || !requests[sequence.lane].allow_memory_reuse ||
        !window.reconstruction_frontier || window.reconstruction_frontier != sequence.text_kv_valid ||
        sequence.execution_frontier != sequence.text_kv_valid ||
        (backend_kv_pages && sequence.mtp_kv_valid != sequence.text_kv_valid)) return;
    capture_memory_rewrite(sequence, KvmemCheckpointKind::Reconstruction);
}

bool ProgramImpl::rewind_memory_query(SequenceState& sequence) {
    auto& window = sequence.window;
    if (!window.prefix_checkpoint || window.query_replayed ||
        window.query_tokens != window.query_end - window.query_begin ||
        sequence.state.read != sequence.state.write || sequence.state.fork_pending) {
        window.query_replayed = true;
        return false;
    }
    const auto& checkpoint = *window.prefix_checkpoint;
    if (checkpoint.prefix.size() != window.query_begin) {
        window.query_replayed = true;
        return false;
    }
    // Reference alignment: admit the retrieval set BEFORE the checkpoint restore. The
    // restore truncates the statistics to the query boundary; scoring afterwards would
    // rank pages against a truncated index. Scoring here sees the complete first-pass
    // statistics, with the checkpoint mean tail temporarily restored so the frontier
    // blocks are scored exactly as captured, and propagates through the checkpoint graph.
    const auto frontier = static_cast<std::uint32_t>(checkpoint.prefix.size());
    const auto pages = kv_pages_for_tokens(frontier);
    window.query_required = kvmem::query_prefix_required(frontier, page_tokens,
        kvmem_options.sink_blocks(), kvmem_options.recent_blocks(), window.media_pages);
    // A masked drafter conditions on the target's trailing sliding window; those pages
    // must stay mandatory so the replayed suffix never reads evicted ring features.
    if (is_masked_draft_backend(speculative_backend)) {
        const auto& draft = parameters.model.config().draft;
        const auto ring_tokens = draft ? draft->sliding_window.value_or(0U) : 0U;
        const auto ring_pages = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(ring_tokens) + page_tokens - 1U) / page_tokens);
        for (std::uint32_t id = pages > ring_pages ? pages - ring_pages : 0U; id < pages; ++id) {
            window.query_required.push_back(id);
        }
        std::sort(window.query_required.begin(), window.query_required.end());
        window.query_required.erase(
            std::unique(window.query_required.begin(), window.query_required.end()),
            window.query_required.end());
    }
    if (kvmem_options.keep) {
        // Structural pins share the mandatory set but stop at 70% of the budget so the
        // retrieval tail still has room. System and tool pages keep their head; the
        // task query keeps its newest tail.
        const std::uint32_t keep_pages = static_cast<std::uint32_t>(
            kvmem_options.selected_tokens / page_tokens);
        const std::uint32_t structural_cap = keep_pages * 70U / 100U;
        const std::uint32_t page_count = static_cast<std::uint32_t>(frontier / page_tokens);
        const auto add_keep = [&](const std::vector<std::uint32_t>& source, bool newest) {
            std::vector<std::uint32_t> pins;
            for (const auto id : source) {
                if (id < page_count) pins.push_back(id);
            }
            std::sort(pins.begin(), pins.end());
            pins.erase(std::unique(pins.begin(), pins.end()), pins.end());
            const auto taken = static_cast<std::uint32_t>(window.query_required.size());
            const auto room = std::min(
                keep_pages > taken ? keep_pages - taken : 0U,
                structural_cap > taken ? structural_cap - taken : 0U);
            if (pins.size() > room) {
                if (newest) {
                    pins.erase(pins.begin(),
                               pins.end() - static_cast<std::ptrdiff_t>(room));
                } else {
                    pins.resize(room);
                }
            }
            window.query_required.insert(window.query_required.end(), pins.begin(), pins.end());
            std::sort(window.query_required.begin(), window.query_required.end());
            window.query_required.erase(
                std::unique(window.query_required.begin(), window.query_required.end()),
                window.query_required.end());
        };
        add_keep(window.keep_system_pages, false);
        add_keep(window.keep_tool_pages, false);
        add_keep(window.keep_task_pages, true);
        add_keep(window.keep_brief_pages, false);
    }
    // Hybrid lexical recall joins the mandatory set after the fixed sink/recent pages and
    // structural pins, within the selection budget.
    if (!window.lexical_pages.empty()) {
        const std::uint32_t keep_pages = static_cast<std::uint32_t>(
            kvmem_options.selected_tokens / page_tokens);
        const std::uint32_t page_count = static_cast<std::uint32_t>(frontier / page_tokens);
        for (const auto id : window.lexical_pages) {
            if (window.query_required.size() >= keep_pages) { break; }
            if (id >= page_count) { continue; }
            if (std::find(window.query_required.begin(), window.query_required.end(), id) !=
                window.query_required.end()) {
                continue;
            }
            window.query_required.push_back(id);
        }
        std::sort(window.query_required.begin(), window.query_required.end());
        window.query_required.erase(
            std::unique(window.query_required.begin(), window.query_required.end()),
            window.query_required.end());
    }
    score_memory_query(sequence, window.query_required, &checkpoint);
    std::vector<std::uint32_t> candidates;
    std::vector<double> scores;
    candidates.reserve(pages);
    scores.reserve(pages);
    for (std::uint32_t id = 0; id < pages; ++id) {
        candidates.push_back(id);
        scores.push_back(window.selector->selection_score(id));
    }
    if (kvmem_options.verify_transfers) {
        // Selection order in page order [0, frontier/64): with LRFU enabled this is the
        // previewed blend actually ranked by pick_scored_blocks, not the raw scorer.
        std::fprintf(stderr, "KVMEM_PRESELECT frontier=%u blocks=%zu scores=",
                     frontier, scores.size());
        for (std::size_t i = 0; i < scores.size(); ++i) {
            std::fprintf(stderr, "%s%.6g", i ? "," : "", scores[i]);
        }
        std::fprintf(stderr, "\n");
    }
    // signed_scores: graph propagation can drive a page's score negative; the selection
    // must still rank (and keep mandatory pages around) instead of rejecting it.
    window.query_selected = window.selector->pick_scored_blocks(
        candidates, scores, window.query_required,
        static_cast<std::uint32_t>(kvmem_options.selected_tokens / page_tokens), true);
    const auto workspace =
        backend_kv_pages
            ? std::max(draft_window, ngram_draft_window) + draft_window
            : (speculative_backend == SpeculativeBackend::SoloSpec ? draft_window + 1U : 0U);
    const auto admission = kvmem::query_replay_plan(
        {window.query_begin, window.query_end}, frontier, sequence.text_kv_valid,
        kvmem_options.query_replay_max_tokens, page_tokens,
        static_cast<std::uint64_t>(window.query_selected.size()),
        kvmem_window_tokens / page_tokens, workspace);
    auto next = window.query_selected;
    for (std::uint32_t id = frontier / page_tokens;
         id < kv_pages_for_tokens(sequence.text_kv_valid); ++id) {
        next.push_back(id);
    }
    std::sort(next.begin(), next.end());
    next.erase(std::unique(next.begin(), next.end()), next.end());
    const bool unchanged = window.query_probe_swaps == window.swaps && next == window.pages;
    if (!admission.admitted || unchanged) {
        // The first-pass view already carries the answer, or the replay cannot fit the
        // bounded window: keep it instead of restoring an identical or worse selection.
        window.query_replayed = true;
        window.query_selected.clear();
        window.query_required.clear();
        if (kvmem_options.verify_transfers) {
            std::fprintf(stderr, "KVMEM_PREFILL_DECISION path=%s reason=%s replay_rows=0\n",
                unchanged ? "unchanged_selection" : "query_replay_skipped",
                unchanged ? "same_attention_view" : admission.reason);
        }
        return false;
    }
    const auto previous_frontier = sequence.text_kv_valid;
    window.query_replayed = true; // Probe Q stays frozen while replay replaces K once.
    window.query_replay_active = true;
    restore_memory_prefix(sequence, checkpoint, false, true);
    if (kvmem_options.verify_transfers) {
        std::fprintf(stderr, "KVMEM_QUERY_REPLAY from=%u to=%u query_tokens=%u replay_rows=%u prefix_match=1 state_exact=1\n",
            previous_frontier, sequence.text_kv_valid, window.query_tokens,
            previous_frontier - sequence.text_kv_valid);
    }
    return true;
}

void ProgramImpl::restore_memory_prefix(SequenceState& sequence, const KvmemPrefixCheckpoint& checkpoint,
                                        bool preserve_view, bool allow_pending, bool resident_native) {
    auto& window = sequence.window;
    const auto frontier = static_cast<std::uint32_t>(checkpoint.prefix.size());
    WindowMemoryBackend backend(*this, sequence, sequence.text_kv_valid);
    const auto descriptor = backend.descriptor();
    const kvmem::CheckpointIdentity expected{descriptor.identity, descriptor.layout, checkpoint.identity.stamp};
    if (!checkpoint.identity.compatible_with(expected) ||
        !(checkpoint.identity.stamp.session == window.stamp.session) ||
        frontier != checkpoint.identity.stamp.frontier || frontier > sequence.ledger.size() ||
        !std::equal(checkpoint.prefix.begin(), checkpoint.prefix.end(), sequence.ledger.begin()) ||
        !checkpoint.prefix_identity.prefix_equals(sequence.prefix_identity, frontier)) {
        throw std::logic_error("KVMem rejected a stale query checkpoint before mutation");
    }
    const auto bytes = state_images->host_layout().image_bytes;
    // All prefix records were made durable at capture. Query appends cannot alter
    // native values/scales in earlier rows; the partial page is explicitly clipped.
    const auto pages = kv_pages_for_tokens(frontier);
    if (window.archive.size() < pages) throw std::logic_error("KVMem checkpoint lost Host prefix");
    for (std::uint32_t id = 0; id < pages; ++id) {
        if (!window.archive[id] || window.host_versions[id] < valid_columns(id, frontier)) {
            throw std::logic_error("KVMem checkpoint has an incomplete native prefix");
        }
    }
    // Reference alignment: a checkpoint is restorable only when its graph accepted
    // exactly this prefix; propagating query scores across two different accepted
    // indexes would mix evidence from discarded suffixes.
    if (checkpoint.graph.accepted_through != frontier ||
        checkpoint.graph.block_tokens != page_tokens) {
        throw std::logic_error("KVMem checkpoint graph has a different accepted prefix");
    }
    window.statistics->truncate_to(frontier);
    window.statistics->restore_mean_checkpoint(frontier, checkpoint.mean_tail);
    window.selector->truncate_to(frontier);
    if (preserve_view) window.selector->restore_retrieval(checkpoint.history);
    window.graph = checkpoint.graph;
    // The discarded suffix must not leak its attention feedback into the restored view.
    window.feedback.restore(checkpoint.feedback);
    window.attention_scope = checkpoint.attention_scope;
    window.statistics_frontier = frontier;
    window.archive.resize(pages);
    window.host_versions.resize(pages);
    window.payload_bytes = pages * backend.page_bytes;
    if (frontier % page_tokens) window.host_versions.back() = frontier % page_tokens;
    // A consumed history has one archive. Rewinding explicitly revokes later states
    // before their payload/statistics can be overwritten; no full-history COW is needed.
    for (const auto kind : kKvmemCheckpointKinds) {
        auto& slot = memory_checkpoint_slot(window, kind);
        if (slot && slot->prefix.size() > frontier) slot.reset();
    }
    sequence.text_kv_valid = frontier;
    if (backend_kv_pages) { sequence.mtp_kv_valid = frontier; sequence.mtp_draft_count = 0; }
    // A masked drafter (DFlash/DSpine) has no backend KV pool but keeps its own ring and
    // conditioning frontier. A query rewind must drop its old proposals, or the replayed
    // suffix answers with the ack tokens the writer used earlier in the prompt.
    if (is_masked_draft_backend(speculative_backend)) {
        sequence.dflash_context_frontier = frontier;
        // DSpine shares DFlash2's all-sliding cyclic ring, so its frontier and floor must be
        // re-anchored after a query restore as well. Only the trailing recent span is
        // guaranteed live in the reselected view.
        const auto recent = std::max<std::uint64_t>(
            static_cast<std::uint64_t>(kvmem_options.recent_blocks()) * page_tokens,
            masked_draft_ring_capacity());
        sequence.dflash_context_floor = frontier > recent
            ? static_cast<std::uint32_t>(frontier - recent) : 0U;
        clamp_masked_draft_floor(sequence);
    }
    // The first pass's query Q features survive the rewind: prepare_window scores the
    // selection with them right after this restore, and the replay's commits do not
    // re-accumulate (query_replayed guards the Q read in commit_memory_statistics).
    ++window.stamp.execution_history;
    state_store->begin_active_overwrite(sequence.state.write);
    std::array<const std::byte*, 1> host{static_cast<const std::byte*>(checkpoint.state->data())};
    state_images->copy_from_host_segments(host, bytes,
        state_store->physical_slot(sequence.state.write), compute_streams);
    device.synchronize();
    if (kvmem_options.verify_transfers) {
        PinnedHostBuffer verify(bytes);
        std::memset(verify.data(), 0, bytes);
        std::array<std::byte*, 1> destination{static_cast<std::byte*>(verify.data())};
        state_images->copy_to_host_segments(state_store->physical_slot(sequence.state.write),
            destination, bytes, compute_streams);
        device.synchronize();
        if (std::memcmp(verify.data(), checkpoint.state->data(), bytes)) {
            throw std::logic_error("KVMem query StateImage restore changed native bytes");
        }
    }
    if (preserve_view) {
        auto restored = std::make_shared<WindowMemoryBackend>(*this, sequence, frontier, resident_native);
        kvmem::MemorySession session(restored);
        // A checkpoint includes already appended reserve rows. Restore its exact
        // view within B+R, then ordinary append pressure restores the B/R split.
        session.prepare(restored->stamp(), checkpoint.resident_pages, checkpoint.resident_pages,
            {kvmem_window_tokens, 0, kvmem_window_tokens, memory_retained_budget});
        for (;;) {
            const auto epoch = memory_io ? memory_io->completion_epoch() : 0;
            if (session.advance() == kvmem::MemoryPhase::Ready) break;
            if (memory_io && session.phase() == kvmem::MemoryPhase::Spilling)
                memory_io->wait_for_completion(epoch, std::chrono::milliseconds(1));
        }
        session.publish();
    } else {
        // The rewind admitted this retrieval set with the complete first-pass statistics;
        // consume it verbatim instead of re-ranking against the truncated index.
        prepare_window(sequence, frontier, frontier, true, allow_pending,
                       kvmem::SelectionReason::Query);
    }
    sequence.tail_hidden_valid = true;
}

std::optional<KvmemHistoryMatch> ProgramImpl::memory_restorable_history(const PreparedPromptData& prompt) const {
    if (!kvmem_window_tokens || !prompt.identity.reusable || (prompt.context_cache.session_key &&
        !prompt.context_cache.update_session_index)) return std::nullopt;
    std::optional<KvmemHistoryMatch> best;
    std::size_t best_frontier = 0;
    unsigned prefix_rejected = 0, identity_rejected = 0, query_rejected = 0, incomplete = 0;
    for (std::size_t index = 0; index < memory_histories.size(); ++index) {
        const auto& history = memory_histories[index];
        if (!history || !history->stamp.valid ||
            history->session_key != prompt.context_cache.session_key) continue;
        for (const auto kind : kKvmemCheckpointKinds) {
            const auto* candidate = memory_checkpoint(*history, kind);
            if (!candidate) continue;
            const auto& checkpoint = *candidate;
            const auto frontier = static_cast<std::uint32_t>(checkpoint.prefix.size());
            const auto pages = kv_pages_for_tokens(frontier);
            bool complete = frontier && checkpoint.state_bytes() &&
                checkpoint.state_bytes() == state_images->host_layout().image_bytes &&
                frontier == checkpoint.identity.stamp.frontier && history->statistics && history->selector &&
                history->statistics_frontier >= frontier && history->archive.size() >= pages &&
                history->host_versions.size() >= pages;
            for (std::uint32_t page = 0; complete && page < pages; ++page)
                complete = history->archive[page] && history->host_versions[page] >= valid_columns(page, frontier);
            if (!complete) { ++incomplete; continue; }
            if (frontier >= prompt.token_ids.size() ||
                !std::equal(checkpoint.prefix.begin(), checkpoint.prefix.end(), prompt.token_ids.begin())) {
                ++prefix_rejected; continue;
            }
            if (!checkpoint.prefix_identity.matches(prompt, frontier)) { ++identity_rejected; continue; }
            if (prompt.token_ids.size() > kvmem_window_tokens && prompt.memory_query &&
                frontier > prompt.memory_query->begin && !memory_same_query(*history, prompt, frontier)) {
                ++query_rejected; continue;
            }
            if (frontier > best_frontier || (frontier == best_frontier && best &&
                    history->publication_order > memory_histories[best->history]->publication_order)) {
                best = KvmemHistoryMatch{index, kind, frontier};
                best_frontier = frontier;
            }
        }
    }
    if (kvmem_options.verify_transfers)
        std::fprintf(stderr, "KVMEM_HISTORY_LOOKUP frontier=%zu prefix_rejected=%u identity_rejected=%u query_rejected=%u incomplete=%u\n",
                     best_frontier, prefix_rejected, identity_rejected, query_rejected, incomplete);
    return best;
}

bool ProgramImpl::prepare_memory_materialization(MaterializationTransaction& transaction) {
    if (!memory_io) return true;
    auto& staged = *requests[transaction.destination.value].prefill;
    if (!staged.memory_restore_frontier || !staged.memory_restore_generation) return true;
    if (transaction.memory_history && !transaction.memory_history->ticket.ready()) return false;
    const auto match = memory_restorable_history(staged.prompt);
    if (!match || match->frontier != staged.memory_restore_frontier ||
        memory_histories[match->history]->stamp.session.id != staged.memory_restore_generation) {
        transaction.memory_history.reset();
        return true; // ordinary quoted-prefix replay remains the fallback
    }
    auto& history = *memory_histories[match->history];
    auto& pending = transaction.memory_history;
    try {
        if (pending) {
            if (pending->history != match->history || pending->generation != history.stamp.session.id)
                throw std::logic_error("prepared SSD history changed owner");
            if (pending->native_ready) return true;
            if (!pending->ticket.ready()) return false;
            pending->ticket.wait();
            auto& work = *pending->work;
            if (pending->checkpoint) {
                auto& checkpoint = memory_checkpoint_slot(history, *pending->checkpoint);
                if (!checkpoint || checkpoint->state || checkpoint->cold_state.size() != work.state.size())
                    throw std::logic_error("prepared state image changed before publication");
                auto state = std::make_unique<PinnedHostBuffer>(work.state.size());
                std::memcpy(state->data(), work.state.data(), work.state.size());
                checkpoint->state = std::move(state);
                checkpoint->cold_state = {};
                pending.reset();
            } else {
                for (std::size_t i = 0; i < work.ids.size(); ++i)
                    if (work.records[i]) history.archive.at(work.ids[i]) = std::move(work.records[i]);
                pending->native_ready = true;
                return true; // leases retain prepared RAM until GPU restoration
            }
        }
        for (const auto kind : kKvmemCheckpointKinds) {
            const auto* checkpoint = memory_checkpoint(history, kind);
            if (!checkpoint || checkpoint->state || !checkpoint->cold_state.size()) continue;
            // A cancelled read may still own this bounded CPU buffer. Let it
            // drain without turning the next cache hit into an allocation error.
            if (memory_state_staging.charged_bytes()) return false;
            auto prepared = std::make_unique<KvmemHistoryPreparation>();
            prepared->history = match->history;
            prepared->generation = history.stamp.session.id;
            prepared->checkpoint = kind;
            prepared->work = std::make_shared<KvmemHistoryPreparation::Work>();
            prepared->work->state_source = checkpoint->cold_state;
            prepared->ticket = memory_io->submit(checkpoint->cold_state.size(),
                [work = prepared->work, storage = memory_state_staging]() mutable {
                    work->state = storage.allocate(work->state_source.size());
                    work->state_source.read(0, work->state.writable_data(), work->state.size());
                });
            pending = std::move(prepared);
            return false;
        }
        auto prepared = std::make_unique<KvmemHistoryPreparation>();
        prepared->history = match->history;
        prepared->generation = history.stamp.session.id;
        prepared->work = std::make_shared<KvmemHistoryPreparation::Work>();
        auto& work = *prepared->work;
        const auto& checkpoint = *memory_checkpoint(history, match->kind);
        for (const auto id : checkpoint.resident_pages) {
            work.ids.push_back(static_cast<std::uint32_t>(id));
            work.sources.push_back(history.archive.at(id).source());
        }
        work.records.resize(work.ids.size());
        work.leases.resize(work.ids.size());
        const auto stride = text_host_kv_page_stride + backend_host_kv_page_stride;
        const auto tail = (match->frontier - 1) / page_tokens;
        prepared->ticket = memory_io->submit(work.ids.size() * stride,
            [work = prepared->work, storage = memory_payload_storage, stride, tail]() mutable {
                for (std::size_t i = 0; i < work->ids.size(); ++i) {
                    auto source = work->sources[i].lease();
                    if (source.data() && work->ids[i] != tail) {
                        work->leases[i] = std::move(source);
                    } else {
                        auto& record = work->records[i];
                        record = storage.allocate(stride);
                        source.read(0, record.writable_data(), stride);
                        work->leases[i] = record.lease();
                    }
                }
                work->sources.clear();
            });
        pending = std::move(prepared);
        return false;
    } catch (const kvmem::MemoryError& error) {
        // Keep the original history valid. Recompute the already quoted prefix
        // using its reserved service budget if an optional cache read fails.
        std::fprintf(stderr, "KVMEM_HISTORY SSD preparation failed; replaying prefix: %s\n", error.what());
        pending.reset();
        staged.memory_restore_generation = 0;
        return true;
    }
}

bool ProgramImpl::restore_memory_history(SequenceState& sequence, RequestControl::Prefill& staged) {
    const auto started = Clock::now();
    const auto match = memory_restorable_history(staged.prompt);
    if (!match) return false;
    auto& history = memory_histories[match->history];
    const auto frontier = std::optional<std::uint32_t>(match->frontier);
    if (*frontier != staged.memory_restore_frontier ||
        staged.memory_restore_generation != history->stamp.session.id) return false;
    // Materialize attachments before consuming the history or mutating native
    // state. A failed read leaves every cold source valid and retryable.
    for (const auto kind : kKvmemCheckpointKinds) {
        auto& slot = memory_checkpoint_slot(*history, kind);
        if (!slot || slot->state || !slot->cold_state.size()) continue;
        auto state = std::make_unique<PinnedHostBuffer>(slot->cold_state.size());
        slot->cold_state.read(0, state->data(), state->size());
        slot->state = std::move(state);
        slot->cold_state = {};
    }
    sequence.window = std::move(*history);
    history.reset();
    auto& window = sequence.window;
    const bool same_query = memory_same_query(window, staged.prompt, *frontier);
    auto checkpoint = std::move(memory_checkpoint_slot(window, match->kind));
    // The previous Program address-space lease has been released. These IDs
    // must never be treated as resident in the new native address space.
    window.pages.clear();
    window.removed_tokens = 0;
    window.reconstruction_frontier = 0;
    window.query_replayed = same_query;
    // A replay admitted by the previous request must not stay active here, and its
    // selection never describes this request's view.
    window.query_replay_active = false;
    window.query_selected.clear();
    window.query_required.clear();
    // Lexical pages belong to the current prompt's query; the caller recomputes them with
    // retain_prompt_spans/choose_lexical_pages right after this restore.
    window.lexical_pages.clear();
    window.query_probe_swaps = window.swaps;
    const auto query = staged.prompt.memory_query.value_or(qwen3_5::TokenSpan{});
    window.query_begin = static_cast<std::uint32_t>(query.begin);
    window.query_end = static_cast<std::uint32_t>(query.begin + query.count);
    if (!same_query) {
        window.query_tokens = 0;
        window.query_rows.clear();
        std::fill(window.query_sum.begin(), window.query_sum.end(), 0.0F);
    }
    // The durable archive already covers the quoted prefix. This is not a
    // native allocation frontier; force-selection creates only B resident rows.
    sequence.text_kv_valid = *frontier;
    if (backend_kv_pages) sequence.mtp_kv_valid = *frontier;
    auto* materialization = std::get_if<MaterializationTransaction>(&context_transaction_);
    const bool resident_native = materialization && materialization->memory_history &&
        materialization->memory_history->native_ready;
    restore_memory_prefix(sequence, *checkpoint, true, false, resident_native);
    if (resident_native) materialization->memory_history.reset();
    if (kvmem_options.lrfu) {
        const auto limit = std::min(window.history_input.size(), staged.prompt.token_ids.size());
        std::size_t prefix = 0;
        while (prefix < limit && window.history_input[prefix] == staged.prompt.token_ids[prefix]) ++prefix;
        const auto input_end = staged.prompt.memory_input_end ? staged.prompt.memory_input_end : staged.prompt.token_ids.size();
        auto count = kvmem::lrfu_prefix_points(window.history_points, prefix, input_end);
        while (count && !window.history_input_identity.matches(staged.prompt, window.history_points[count - 1].input_end))
            --count;
        window.history_points.resize(count);
        window.selector->restore_retrieval(count ? window.history_points.back().state : kvmem::LrfuState{});
        if (kvmem_options.verify_transfers) std::fprintf(stderr,
            "KVMEM_LRFU_BEGIN parent=%llu inherited_inputs=%zu\n",
            static_cast<unsigned long long>(window.selector->retrieval_checkpoint().round), count);
    }
    window.selector->begin_retrieval_round();
    if (backend_kv_pages) {
        // An MTP row combines target hidden at i with the embedding of token i+1.
        // Prefix identity proves only [0,frontier), so its last MTP row must be
        // rebuilt using this request's first suffix token before it is trusted.
        const auto last = *frontier - 1U;
        sequence.mtp_kv_valid = last;
        trim_sequence_kv(sequence, *frontier, last);
        ensure_sequence_kv_mapped(sequence, *frontier, *frontier);
        const auto selectors = state_selectors(sequence);
        execution::PrefillContext bridge{
            {device, parameters, work, state_images->linear(0),
             replay_records ? &*replay_records : nullptr, io, prefill_hidden, prefill_chunk,
             proposal_head, stage_runtime.get(), rope_yarn, fast_prefill_kernel,
             mtp_attention_window},
            text_kv_view(sequence), mtp_kv_view(sequence), decoder->text_kv,
            decoder->mtp_cache(), nullptr, *frontier, nullptr, nullptr,
            selectors.source, selectors.destination, 0, 0};
        bridge.cache_position_shift = window.removed_tokens;
        set_device_i32(io.rope_delta, sequence.rope_delta +
            checked_i32(window.removed_tokens, "restored MTP cache shift"));
        auto token = io.mtp->target_input_ids.slice(0, 0, 1);
        set_device_i32(token, staged.prompt.token_ids[*frontier]);
        const auto tokens = staged.prompt.token_ids.size();
        const std::array<std::int32_t, 3> rope{
            staged.prompt.positions.at(last), staged.prompt.positions.at(tokens + last),
            staged.prompt.positions.at(2 * tokens + last)};
        mark_workspace_usage(workspace_plan.mtp_prefill);
        if (staged.vision) {
            execution::mtp_bridge_multimodal(bridge, staged.prompt, *staged.vision,
                {.previous_hidden = &sequence.tail_hidden,
                 .position = checked_i32(last, "restored MTP tail"), .rope_position = rope});
        } else {
            execution::mtp_bridge_and_propose(bridge, token, sequence.tail_hidden,
                checked_i32(last, "restored MTP tail"), rope, false);
        }
        device.synchronize();
        work.reset();
        sequence.mtp_kv_valid = *frontier;
        commit_sequence_kv(sequence, *frontier, *frontier);
        window.host_versions.at(last / page_tokens) = 0;
        // Same-boundary query replay can restore before another view switch.
        archive_memory_window(sequence);
    }
    if (*frontier == memory_checkpoint_frontier(sequence, staged.prompt_tokens, true))
        window.prefix_checkpoint = std::move(checkpoint);
    else
        // An exact replay can start at the input capture boundary, so prefill
        // will not cross it again. Keep the restored complete state for repeats
        // and cancellation recovery; restoring does not consume its payload.
        memory_checkpoint_slot(window, match->kind) = std::move(checkpoint);
    staged.base = *frontier;
    staged.cursor = *frontier;
    ++memory_history_hits;
    if (kvmem_options.verify_transfers) {
        std::fprintf(stderr, "KVMEM_HISTORY_RESTORE frontier=%u kind=%u same_query=%u prefix_match=1 state_exact=1 restore_ms=%.3f\n",
            *frontier, static_cast<unsigned>(match->kind), same_query ? 1U : 0U,
            std::chrono::duration<double, std::milli>(Clock::now() - started).count());
    }
    return true;
}

void ProgramImpl::reserve_memory_history(SequenceState& sequence, RequestControl& request,
                                         const PreparedPromptData& prompt) {
    const auto& key = prompt.context_cache.session_key;
    if (key && prompt.context_cache.update_session_index) {
        MemoryPublication* target = nullptr;
        for (auto& publication : memory_publications) {
            if (publication.key == key) { target = &publication; break; }
            if (!publication.key) { target = &publication; }
        }
        if (!target) {
            for (auto& publication : memory_publications) {
                const bool active = std::any_of(requests.begin(), requests.end(), [&](const auto& value) {
                    return value.memory_session_key == publication.key;
                });
                const bool retained = std::any_of(memory_histories.begin(), memory_histories.end(), [&](const auto& value) {
                    return value && value->session_key == publication.key;
                });
                if (!active && !retained && (!target || publication.order < target->order)) target = &publication;
            }
        }
        if (!target) throw std::logic_error("KVMem publication table has no reclaimable entry");
        if (target->key != key) { target->key = key; target->order = 0; }
        target->order = std::max(target->order, sequence.window.publication_order);
    }
    if (!sequence.window.statistics) ++memory_history_misses;
    // An explicit fresh request invalidates only its own lineage. A caller that
    // forbids index updates cannot consume or erase the named cached history.
    if (!request.allow_memory_reuse && prompt.context_cache.update_session_index) {
        for (auto& history : memory_histories) {
            if (history && history->session_key == prompt.context_cache.session_key &&
                history->publication_order <= sequence.window.publication_order) history.reset();
        }
    }
    std::uint64_t reserved = 0;
    for (const auto& active : requests) reserved += active.memory_payload_reservation;
    if (reserved > memory_retained_budget) {
        throw std::logic_error("KVMem active payload reservations exceed admission capacity");
    }
    auto available = memory_retained_budget - reserved;
    for (;;) {
        std::uint64_t cached_bytes = memory_idle_transfer ? memory_idle_transfer->work->destination.size() : 0;
        std::optional<std::size_t> victim;
        for (std::size_t index = 0; index < memory_histories.size(); ++index) {
            const auto& history = memory_histories[index];
            if (!history) continue;
            cached_bytes += history->payload_bytes;
            for (const auto kind : kKvmemCheckpointKinds)
                if (const auto* checkpoint = memory_checkpoint(*history, kind))
                    cached_bytes += checkpoint->cold_state.size();
            if (!victim || history->publication_order < memory_histories[*victim]->publication_order) victim = index;
        }
        if (cached_bytes <= available) break;
        if (!victim) throw std::logic_error("KVMem retained Host accounting has no victim");
        memory_histories[*victim].reset();
        ++memory_history_evictions;
    }
}

void ProgramImpl::retain_memory_history(SequenceState& sequence, const RequestControl& request) noexcept {
    // A cancelled request can retain an earlier complete checkpoint, but cannot
    // move a transaction whose backend still addresses the active sequence.
    sequence.window.pending_window.reset();
    sequence.window.pending_append.reset();
    if (!kvmem_window_tokens || !request.allow_memory_reuse || !sequence.window.stamp.valid ||
        (!sequence.window.prefix_checkpoint && !sequence.window.endpoint_checkpoint &&
         !sequence.window.input_checkpoint && !sequence.window.reconstruction_checkpoint)) {
        return;
    }
    auto& window = sequence.window;
    if (window.session_key && !window.update_session_index) return;
    if (window.session_key) {
        for (const auto& publication : memory_publications) {
            if (publication.key == window.session_key && publication.order > window.publication_order) return;
        }
    }
    std::uint32_t frontier = 0;
    for (const auto kind : kKvmemCheckpointKinds)
        if (const auto* checkpoint = memory_checkpoint(window, kind))
            frontier = std::max(frontier, static_cast<std::uint32_t>(checkpoint->prefix.size()));
    const auto pages = kv_pages_for_tokens(frontier);
    if (!pages || pages > window.archive.size() || pages > window.host_versions.size() ||
        !window.archive.front()) return;
    const auto page_bytes = window.archive.front().size();
    // All slots share one archive through the latest complete checkpoint.
    // Uncommitted/cancelled rows past that frontier are never retained.
    window.archive.resize(pages);
    window.host_versions.resize(pages);
    window.payload_bytes = pages * page_bytes;
    std::optional<std::size_t> destination;
    std::optional<std::size_t> oldest;
    std::size_t count = 0;
    for (std::size_t index = 0; index < memory_histories.size(); ++index) {
        auto& history = memory_histories[index];
        if (!history) { if (!destination) destination = index; continue; }
        ++count;
        if (window.session_key && history->session_key == window.session_key) {
            if (history->publication_order > window.publication_order) return;
            destination = index;
            break;
        }
        if (!oldest || history->publication_order < memory_histories[*oldest]->publication_order) oldest = index;
    }
    if (count >= kvmem_options.retained_sessions && (!destination || !memory_histories[*destination])) {
        destination = oldest;
        ++memory_history_evictions;
    }
    if (!destination) return;
    // Capture already completed every Host copy. The active state's later
    // writes and unpublished output never become this checkpoint's contents.
    for (auto& record : window.archive) record.seal();
    memory_histories[*destination].emplace(std::move(window));
    if (memory_io && memory_payload_storage.disk_bytes()) memory_idle_requested = true;

}

bool ProgramImpl::memory_maintenance_pending() const noexcept {
    return memory_io && (memory_idle_requested || memory_idle_transfer);
}

bool ProgramImpl::progress_memory_storage() {
    if (!memory_maintenance_pending()) return false;
    bool changed = false;
    const auto being_restored = [&](std::uint64_t generation) {
        const auto* transaction = std::get_if<MaterializationTransaction>(&context_transaction_);
        if (!transaction) return false;
        const auto& prefill = requests[transaction->destination.value].prefill;
        return prefill && prefill->memory_restore_frontier && prefill->memory_restore_generation == generation;
    };
    if (memory_idle_transfer) {
        auto& pending = *memory_idle_transfer;
        if (!pending.ticket.ready()) return false;
        try {
            pending.ticket.wait();
            auto& history = memory_histories.at(pending.history);
            if (history && history->stamp.session.id == pending.generation && !being_restored(pending.generation)) {
                auto& checkpoint = memory_checkpoint_slot(*history, pending.kind);
                if (checkpoint && checkpoint->state == pending.source && !checkpoint->cold_state.size()) {
                    checkpoint->cold_state = std::move(pending.work->destination);
                    checkpoint->state.reset();
                }
            }
        } catch (const std::exception& error) {
            std::fprintf(stderr, "KVMEM_IDLE state spill retained RAM: %s\n", error.what());
            memory_idle_requested = false; // retry on a subsequent retention boundary
        }
        memory_idle_transfer.reset(); // pinned owner is released on this engine thread
        changed = true;
    }
    if (!memory_idle_requested || has_context_transaction()) return changed;
    memory_idle_requested = false;
    const auto disk = memory_payload_storage.spill_file();
    std::uint64_t used = 0;
    for (const auto& active : requests) used += active.memory_payload_reservation;
    for (const auto& history : memory_histories) {
        if (!history) continue;
        used += history->payload_bytes;
        for (const auto kind : kKvmemCheckpointKinds)
            if (const auto* checkpoint = memory_checkpoint(*history, kind)) used += checkpoint->cold_state.size();
    }
    // One background image at a time. Its original pinned owner is retained,
    // so there is no second full state-image allocation and no worker CUDA call.
    for (std::size_t index = 0; index < memory_histories.size(); ++index) {
        const auto& history = memory_histories[index];
        if (!history) continue;
        for (const auto kind : kKvmemCheckpointKinds) {
            const auto* checkpoint = memory_checkpoint(*history, kind);
            if (!checkpoint || !checkpoint->state || checkpoint->cold_state.size()) continue;
            const auto bytes = checkpoint->state->size();
            if (used > memory_retained_budget || bytes > memory_retained_budget - used ||
                bytes > disk->capacity_bytes() - disk->charged_bytes()) continue;
            try {
                auto pending = std::make_unique<KvmemIdleTransfer>();
                pending->history = index;
                pending->generation = history->stamp.session.id;
                pending->kind = kind;
                pending->source = checkpoint->state;
                pending->work = std::make_shared<KvmemIdleTransfer::Work>();
                pending->work->destination = disk->reserve(bytes);
                pending->work->data = pending->source->data();
                pending->work->bytes = bytes;
                pending->ticket = memory_io->submit(bytes, [work = pending->work] {
                    work->destination.write(0, work->data, work->bytes);
                });
                memory_idle_transfer = std::move(pending);
                memory_idle_requested = true;
                return true;
            } catch (const std::exception& error) {
                std::fprintf(stderr, "KVMEM_IDLE state spill retained RAM: %s\n", error.what());
                return changed;
            }
        }
    }
    return changed;
}

} // namespace ninfer::models::qwen3_5::detail
