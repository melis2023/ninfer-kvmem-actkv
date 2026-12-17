#include "core/device.h"
#include "core/pinned_memory.h"
#include "cuda_availability.h"
#include "models/qwen3_5/state/state_image.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace q36 = ninfer::models::qwen3_5;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

using ninfer::test::cuda_unavailable;

struct PlannedPool {
    q36::StateImageDeviceLayout layout;
    std::size_t bytes = 0;
};

PlannedPool plan_pool(bool dflash, std::int32_t slots = 4, bool dflash2 = false,
                      bool sealed = false) {
    q36::StateImageSpec spec{
        .linear =
            {
                .layers         = 2,
                .conv_channels  = 5,
                .conv_width     = 3,
                .value_heads    = 2,
                .value_head_dim = 4,
                .key_head_dim   = 3,
                .slot_count     = slots,
                .conv_dtype     = ninfer::DType::BF16,
            },
        .hidden = 7,
    };
    if (dflash) {
        spec.dflash_local = dflash2
                                ? q36::DFlashLocalStateSpec{.layers   = 5,
                                                            .capacity = 2048,
                                                            .kv_heads = 8,
                                                            .head_dim = 128}
                                : q36::DFlashLocalStateSpec{
                                      .layers = 2, .capacity = 17, .kv_heads = 2, .head_dim = 4};
    }
    if (sealed) {
        spec.sealed_edges = q36::SealedEdgeStateSpec{.layers = 3, .kv_heads = 2, .head_dim = 128};
    }
    ninfer::LayoutBuilder builder;
    q36::StateImageDeviceLayout layout = q36::plan_state_image_device_pool(builder, spec);
    return {.layout = std::move(layout), .bytes = builder.finish(256)};
}

// cudaMemset runs on the legacy default stream, which the context's non-blocking streams do not
// wait for: finish it before a copy on them reads the bytes.
void set_bytes(const ninfer::Tensor& tensor, unsigned char value) {
    CUDA_CHECK(cudaMemset(tensor.data, value, tensor.bytes()));
    CUDA_CHECK(cudaDeviceSynchronize());
}

void expect_bytes(const ninfer::Tensor& tensor, unsigned char expected, std::string_view label) {
    std::vector<unsigned char> host(tensor.bytes());
    CUDA_CHECK(cudaMemcpy(host.data(), tensor.data, host.size(), cudaMemcpyDeviceToHost));
    for (const unsigned char value : host) {
        if (value != expected) {
            ++failures;
            std::cerr << "FAIL: " << label << " differs\n";
            return;
        }
    }
}

// One role of a layer's edges in a slot, on the only rank.
ninfer::Tensor edge_bytes(const q36::StateImageDevicePool& pool, std::uint32_t layer, bool values,
                          std::int32_t slot) {
    const ninfer::SealedKVEdges edges = pool.sealed_edges(layer, 0);
    return ninfer::Tensor((values ? edges.values : edges.keys) + slot * edges.slot_bytes,
                          ninfer::DType::U8,
                          {static_cast<std::int32_t>(pool.host_layout().sealed_edge_role_bytes)});
}

std::uint32_t edge_layers(const q36::StateImageDevicePool& pool) {
    const auto& spec = pool.host_layout().spec.sealed_edges;
    return spec ? spec->layers : 0;
}

void fill_slot(q36::StateImageDevicePool& pool, std::int32_t slot, unsigned char base) {
    for (std::uint32_t layer = 0; layer < pool.linear().layer_count(); ++layer) {
        set_bytes(pool.linear().conv_slot(layer, slot), static_cast<unsigned char>(base + layer));
        set_bytes(pool.linear().recurrent_slot(layer, slot),
                  static_cast<unsigned char>(base + 0x10 + layer));
    }
    set_bytes(pool.continuation_hidden_slot(slot), static_cast<unsigned char>(base + 0x20));
    if (ninfer::CyclicKVCache* local = pool.dflash_local(); local != nullptr) {
        for (std::uint32_t layer = 0; layer < local->layer_count(); ++layer) {
            const auto view = local->layer_view(layer);
            set_bytes(view.k.slice(3, slot, 1), static_cast<unsigned char>(base + 0x30 + layer));
            set_bytes(view.v.slice(3, slot, 1), static_cast<unsigned char>(base + 0x40 + layer));
        }
    }
    for (std::uint32_t layer = 0; layer < edge_layers(pool); ++layer) {
        set_bytes(edge_bytes(pool, layer, false, slot),
                  static_cast<unsigned char>(base + 0x50 + layer));
        set_bytes(edge_bytes(pool, layer, true, slot),
                  static_cast<unsigned char>(base + 0x60 + layer));
    }
}

void expect_slot(q36::StateImageDevicePool& pool, std::int32_t slot, unsigned char base,
                 std::string_view label) {
    for (std::uint32_t layer = 0; layer < pool.linear().layer_count(); ++layer) {
        expect_bytes(pool.linear().conv_slot(layer, slot), static_cast<unsigned char>(base + layer),
                     label);
        expect_bytes(pool.linear().recurrent_slot(layer, slot),
                     static_cast<unsigned char>(base + 0x10 + layer), label);
    }
    expect_bytes(pool.continuation_hidden_slot(slot), static_cast<unsigned char>(base + 0x20),
                 label);
    if (ninfer::CyclicKVCache* local = pool.dflash_local(); local != nullptr) {
        for (std::uint32_t layer = 0; layer < local->layer_count(); ++layer) {
            const auto view = local->layer_view(layer);
            expect_bytes(view.k.slice(3, slot, 1), static_cast<unsigned char>(base + 0x30 + layer),
                         label);
            expect_bytes(view.v.slice(3, slot, 1), static_cast<unsigned char>(base + 0x40 + layer),
                         label);
        }
    }
    for (std::uint32_t layer = 0; layer < edge_layers(pool); ++layer) {
        expect_bytes(edge_bytes(pool, layer, false, slot),
                     static_cast<unsigned char>(base + 0x50 + layer), label);
        expect_bytes(edge_bytes(pool, layer, true, slot),
                     static_cast<unsigned char>(base + 0x60 + layer), label);
    }
}

void expect_zero_slot(q36::StateImageDevicePool& pool, std::int32_t slot, std::string_view label) {
    for (std::uint32_t layer = 0; layer < pool.linear().layer_count(); ++layer) {
        expect_bytes(pool.linear().conv_slot(layer, slot), 0, label);
        expect_bytes(pool.linear().recurrent_slot(layer, slot), 0, label);
    }
    expect_bytes(pool.continuation_hidden_slot(slot), 0, label);
    if (ninfer::CyclicKVCache* local = pool.dflash_local(); local != nullptr) {
        for (std::uint32_t layer = 0; layer < local->layer_count(); ++layer) {
            const auto view = local->layer_view(layer);
            expect_bytes(view.k.slice(3, slot, 1), 0, label);
            expect_bytes(view.v.slice(3, slot, 1), 0, label);
        }
    }
    for (std::uint32_t layer = 0; layer < edge_layers(pool); ++layer) {
        expect_bytes(edge_bytes(pool, layer, false, slot), 0, label);
        expect_bytes(edge_bytes(pool, layer, true, slot), 0, label);
    }
}

void test_host_roundtrip(bool dflash, ninfer::DeviceContext& device, bool dflash2 = false,
                         bool sealed = false) {
    PlannedPool planned = plan_pool(dflash, 2, dflash2, sealed);
    if (dflash2) {
        expect(q36::in_place_state_transfer_work(planned.layout.host).payload_bytes ==
                   40ULL * 1024 * 1024,
               "DFlash2 local snapshot must transfer exactly 40 MiB");
    }
    ninfer::DeviceArena arena(planned.bytes);
    q36::StateImageDevicePool pool({arena.base(), arena.capacity()}, planned.layout);
    fill_slot(pool, 0, dflash ? 0x19 : 0x25);
    pool.zero_slot(1, device.stream);

    q36::HostStatePool host(planned.layout.host, 1);
    const auto handle = host.allocate();
    expect(handle.has_value(), "HostStatePool allocates its fixed slot");
    expect(!host.allocate().has_value(), "HostStatePool reports capacity exhaustion");
    expect(host.occupied() == 1, "HostStatePool occupied count after allocation");

    pool.copy_to_host(0, host.writable_view(*handle), device.stream);
    device.synchronize();
    pool.copy_from_host(host.view(*handle), 1, device.stream);
    device.synchronize();
    expect_slot(pool, 1, dflash ? 0x19 : 0x25,
                dflash ? "DFlash Host roundtrip" : "common Host roundtrip");

    const q36::HostStateSlotHandle stale = *handle;
    expect(host.release(stale), "HostStatePool releases a live handle");
    expect(host.occupied() == 0, "HostStatePool occupied count after release");
    bool stale_view_rejected = false;
    try {
        (void)host.view(stale);
    } catch (const std::invalid_argument&) { stale_view_rejected = true; }
    expect(stale_view_rejected, "HostStatePool rejects a stale view");
    const auto reused = host.allocate();
    expect(reused && reused->index == stale.index && reused->generation != stale.generation,
           "HostStatePool reuse advances generation");
    expect(!host.release(stale), "HostStatePool rejects stale release");
    expect(host.release(*reused), "HostStatePool releases the reused slot");
}

// Segmented Host images (hybrid prefix cache slabs): the packed image split into fixed-size
// segments at scattered addresses must hold exactly the contiguous packed bytes, and restore them.
// An odd segment size splits components mid-way.
void test_segmented_roundtrip(bool dflash, ninfer::DeviceContext& device, bool dflash2 = false,
                              bool sealed = false) {
    PlannedPool planned = plan_pool(dflash, 2, dflash2, sealed);
    ninfer::DeviceArena arena(planned.bytes);
    q36::StateImageDevicePool pool({arena.base(), arena.capacity()}, planned.layout);
    fill_slot(pool, 0, dflash ? 0x31 : 0x47);
    pool.zero_slot(1, device.stream);

    const std::size_t image_bytes   = planned.layout.host.image_bytes;
    const std::size_t segment_bytes = 777;
    const std::size_t segments      = (image_bytes + segment_bytes - 1) / segment_bytes;
    // Neither copy writes the padding between components, and pinned memory comes uninitialized
    // (or holds what an earlier allocation left): give both images the same padding.
    constexpr int kPadding = 0xA5;
    q36::HostStatePool contiguous(planned.layout.host, 1);
    const auto handle = contiguous.allocate();
    std::memset(contiguous.writable_view(*handle).data, kPadding, image_bytes);
    pool.copy_to_host(0, contiguous.writable_view(*handle), device.stream);

    ninfer::PinnedHostBuffer backing(segments * segment_bytes);
    std::memset(backing.data(), kPadding, backing.size());
    auto* base = static_cast<std::byte*>(backing.data());
    std::vector<std::byte*> scattered;
    for (std::size_t segment = 0; segment < segments; ++segment) {
        scattered.push_back(base + (segments - 1U - segment) * segment_bytes);
    }
    pool.copy_to_host_segments(0, scattered, segment_bytes, device.stream);
    device.synchronize();

    const std::byte* packed = contiguous.view(*handle).data;
    bool equal              = true;
    for (std::size_t offset = 0; offset < image_bytes; ++offset) {
        equal =
            equal && scattered[offset / segment_bytes][offset % segment_bytes] == packed[offset];
    }
    expect(equal, "segmented StateImage bytes differ from the packed image");

    const std::vector<const std::byte*> sources(scattered.begin(), scattered.end());
    pool.copy_from_host_segments(sources, segment_bytes, 1, device.stream);
    device.synchronize();
    expect_slot(pool, 1, dflash ? 0x31 : 0x47, "segmented Host roundtrip");

    // Part by part (the order a hybrid restore lands them: the rest, then each linear layer)
    // rebuilds the same slot.
    pool.zero_slot(1, device.stream);
    pool.copy_from_host_segments(sources, segment_bytes, 1,
                                 q36::StateImagePart{.kind = q36::StateImagePart::Kind::Rest},
                                 device.stream);
    for (std::uint32_t layer = 0; layer < pool.linear().layer_count(); ++layer) {
        pool.copy_from_host_segments(
            sources, segment_bytes, 1,
            q36::StateImagePart{.kind = q36::StateImagePart::Kind::LinearLayer, .layer = layer},
            device.stream);
    }
    device.synchronize();
    expect_slot(pool, 1, dflash ? 0x31 : 0x47, "per-part segmented Host roundtrip");
    bool layer_rejected = false;
    try {
        pool.copy_from_host_segments(
            sources, segment_bytes, 1,
            q36::StateImagePart{.kind  = q36::StateImagePart::Kind::LinearLayer,
                                .layer = pool.linear().layer_count()},
            device.stream);
    } catch (const std::out_of_range&) { layer_rejected = true; }
    expect(layer_rejected, "an out-of-range StateImage linear layer was accepted");

    bool short_rejected = false;
    try {
        pool.copy_to_host_segments(0, std::span<std::byte* const>(scattered.data(), 1),
                                   segment_bytes, device.stream);
    } catch (const std::invalid_argument&) { short_rejected = true; }
    expect(short_rejected || segments == 1, "segments that do not cover the image were accepted");
    (void)contiguous.release(*handle);
}

// A fork copies the state that a pass writes in place, the DFlash local state and the sealed edges,
// and leaves the Linear Attention state that the pass reads from the source slot.
void test_in_place_copy(ninfer::DeviceContext& device) {
    PlannedPool common = plan_pool(false, 2);
    ninfer::DeviceArena common_arena(common.bytes);
    expect(!q36::StateImageDevicePool({common_arena.base(), common_arena.capacity()}, common.layout)
                .has_in_place_state(),
           "a common StateImage has in-place state");
    PlannedPool planned = plan_pool(true, 2, false, true);
    ninfer::DeviceArena arena(planned.bytes);
    q36::StateImageDevicePool pool({arena.base(), arena.capacity()}, planned.layout);
    expect(pool.has_in_place_state(), "a sealed StateImage has no in-place state");
    fill_slot(pool, 0, 0x03);
    fill_slot(pool, 1, 0x80);
    pool.copy_in_place(0, 1, device.stream);
    device.synchronize();
    expect_slot(pool, 0, 0x03, "in-place copy source isolation");
    expect_bytes(pool.linear().conv_slot(0, 1), 0x80, "in-place copy touched the GDN state");
    expect_bytes(pool.continuation_hidden_slot(1), 0xA0, "in-place copy touched the hidden");
    expect_bytes(pool.dflash_local()->layer_view(1).v.slice(3, 1, 1), 0x44, "in-place DFlash copy");
    for (std::uint32_t layer = 0; layer < edge_layers(pool); ++layer) {
        expect_bytes(edge_bytes(pool, layer, false, 1), static_cast<unsigned char>(0x53 + layer),
                     "in-place copy of the key edges");
        expect_bytes(edge_bytes(pool, layer, true, 1), static_cast<unsigned char>(0x63 + layer),
                     "in-place copy of the value edges");
    }
}

// Tensor parallelism: two shards hold unequal parts of every layer's channels and heads (one value
// head and four channels, two and six). A host image keeps each layer's parts side by side in part
// order and restores each part to its shard.
void test_parted_roundtrip() {
    const int ids[] = {0, 0};
    ninfer::DeviceContext device(std::span<const int>(ids, 2));
    const q36::StateImageSpec spec{
        .linear =
            {
                .layers         = 3,
                .conv_channels  = 10,
                .conv_width     = 3,
                .value_heads    = 3,
                .value_head_dim = 4,
                .key_head_dim   = 3,
                .slot_count     = 2,
                .conv_dtype     = ninfer::DType::BF16,
            },
        .hidden       = 7,
        .sealed_edges = q36::SealedEdgeStateSpec{.layers = 2, .kv_heads = 3, .head_dim = 128},
    };
    ninfer::LayoutBuilder first, second;
    ninfer::LayoutBuilder* builders[] = {&first, &second};
    const q36::StateImageShard shards[] = {
        {.rank = 0, .first_layer = 0, .layers = 3, .part = 0, .value_heads = 1, .conv_channels = 4},
        {.rank = 1, .first_layer = 0, .layers = 3, .part = 1, .value_heads = 2, .conv_channels = 6}};
    const q36::SealedEdgeShard edge_shards[] = {
        {.rank = 0, .first_layer = 0, .layers = 2, .first_head = 0, .kv_heads = 1},
        {.rank = 1, .first_layer = 0, .layers = 2, .first_head = 1, .kv_heads = 2}};
    const q36::StateImageDeviceLayout layout =
        q36::plan_state_image_device_pool(builders, shards, spec, edge_shards);
    ninfer::DeviceArena arena0(first.finish(256)), arena1(second.finish(256));
    const ninfer::DeviceSpan backings[] = {{arena0.base(), arena0.capacity()},
                                           {arena1.base(), arena1.capacity()}};
    q36::StateImageDevicePool pool(backings, layout);
    expect(pool.shard_count() == 2 && pool.linear(0).layer_count() == 3 &&
               pool.linear(0).conv_slot(0, 0).ne[0] == 4 &&
               pool.linear(1).conv_slot(0, 0).ne[0] == 6,
           "each part holds every layer with its own channels");
    // A part's heads of one role of a layer's edges.
    const std::size_t edge_head_bytes = layout.host.sealed_edge_role_bytes / 3;
    const auto edges = [&](std::uint32_t layer, std::size_t part, bool values, std::int32_t slot) {
        const ninfer::SealedKVEdges view = pool.sealed_edges(layer, part);
        return ninfer::Tensor((values ? view.values : view.keys) + slot * view.slot_bytes,
                              ninfer::DType::U8,
                              {static_cast<std::int32_t>(edge_head_bytes * (part + 1))});
    };
    const auto edge_mark = [](std::uint32_t layer, std::size_t part, bool values) {
        return static_cast<unsigned char>(0xB0 + 8 * layer + 2 * part + (values ? 1 : 0));
    };
    const auto fill = [&](std::int32_t slot, unsigned char base) {
        for (std::size_t part = 0; part < 2; ++part) {
            for (std::uint32_t layer = 0; layer < 3; ++layer) {
                const auto mark = static_cast<unsigned char>(base + 0x10 * part + layer);
                set_bytes(pool.linear(part).conv_slot(layer, slot), mark);
                set_bytes(pool.linear(part).recurrent_slot(layer, slot),
                          static_cast<unsigned char>(mark + 0x40));
            }
        }
        set_bytes(pool.continuation_hidden_slot(slot), static_cast<unsigned char>(base + 0x80));
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t layer = i / 4;
            const std::size_t part    = i / 2 % 2;
            set_bytes(edges(layer, part, i % 2 != 0, slot),
                      slot == 0 ? edge_mark(layer, part, i % 2 != 0) : 0);
        }
    };
    fill(0, 0x01);
    fill(1, 0x00);
    q36::HostStatePool host(layout.host, 1);
    const auto handle = host.allocate();
    const ninfer::RankStreams streams = ninfer::RankStreams::compute(device);
    pool.copy_to_host(0, host.writable_view(*handle), streams);
    device.synchronize();
    const std::byte* image = host.view(*handle).data;
    const std::size_t conv[]      = {pool.linear(0).conv_slot(0, 0).bytes(),
                                     pool.linear(1).conv_slot(0, 0).bytes()};
    const std::size_t recurrent[] = {pool.linear(0).recurrent_slot(0, 0).bytes(),
                                     pool.linear(1).recurrent_slot(0, 0).bytes()};
    bool laid_out = true;
    for (std::uint32_t layer = 0; layer < 3; ++layer) {
        for (std::size_t part = 0; part < 2; ++part) {
            const auto mark = std::byte(0x01 + 0x10 * part + layer);
            const std::size_t conv_offset = layout.host.linear_conv.offset +
                                            layer * layout.host.linear_conv_layer_bytes +
                                            (part == 0 ? 0 : conv[0]);
            const std::size_t recurrent_offset =
                layout.host.linear_recurrent.offset +
                layer * layout.host.linear_recurrent_layer_bytes + (part == 0 ? 0 : recurrent[0]);
            laid_out = laid_out && image[conv_offset] == mark &&
                       image[conv_offset + conv[part] - 1] == mark &&
                       image[recurrent_offset] == std::byte(0x41 + 0x10 * part + layer) &&
                       image[recurrent_offset + recurrent[part] - 1] ==
                           std::byte(0x41 + 0x10 * part + layer);
        }
    }
    expect(laid_out && conv[0] + conv[1] == layout.host.linear_conv_layer_bytes &&
               recurrent[0] + recurrent[1] == layout.host.linear_recurrent_layer_bytes,
           "a host image keeps a layer's parts side by side");
    for (int i = 0; i < 8; ++i) {
        const std::uint32_t layer = i / 4;
        const std::size_t part    = i / 2 % 2;
        const std::size_t offset  = layout.host.sealed_edges->offset +
                                   (2 * layer + i % 2) * layout.host.sealed_edge_role_bytes +
                                   part * edge_head_bytes;
        const auto mark = std::byte(edge_mark(layer, part, i % 2 != 0));
        expect(image[offset] == mark && image[offset + edge_head_bytes * (part + 1) - 1] == mark,
               "a host image keeps a sealed layer's KV heads in order");
    }
    pool.copy_from_host(host.view(*handle), 1, streams);
    device.synchronize();
    for (std::size_t part = 0; part < 2; ++part) {
        for (std::uint32_t layer = 0; layer < 3; ++layer) {
            const auto mark = static_cast<unsigned char>(0x01 + 0x10 * part + layer);
            expect_bytes(pool.linear(part).conv_slot(layer, 1), mark, "parted conv restore");
            expect_bytes(pool.linear(part).recurrent_slot(layer, 1),
                         static_cast<unsigned char>(mark + 0x40), "parted recurrent restore");
        }
    }
    for (int i = 0; i < 8; ++i) {
        const std::uint32_t layer = i / 4;
        const std::size_t part    = i / 2 % 2;
        expect_bytes(edges(layer, part, i % 2 != 0, 1), edge_mark(layer, part, i % 2 != 0),
                     "parted sealed edge restore");
    }
    ninfer::LayoutBuilder unused, unused2;
    ninfer::LayoutBuilder* two[] = {&unused, &unused2};
    const auto refused = [&](std::span<const q36::StateImageShard> bad) {
        try {
            (void)q36::plan_state_image_device_pool(two, bad, spec, edge_shards);
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    const q36::StateImageShard incomplete[] = {
        {.rank = 0, .first_layer = 0, .layers = 3, .part = 0, .value_heads = 1, .conv_channels = 4}};
    expect(refused(incomplete), "a run of layers missing a part was accepted");
    const q36::StateImageShard overfull[] = {
        {.rank = 0, .first_layer = 0, .layers = 3, .part = 0, .value_heads = 2, .conv_channels = 6},
        {.rank = 1, .first_layer = 0, .layers = 3, .part = 1, .value_heads = 2, .conv_channels = 6}};
    expect(refused(overfull), "parts holding more heads than a layer has were accepted");
    const q36::StateImageShard mixed[] = {
        {.rank = 0, .first_layer = 0, .layers = 3, .part = 0},
        {.rank = 1, .first_layer = 0, .layers = 3, .part = 1, .value_heads = 2, .conv_channels = 6}};
    expect(refused(mixed), "a whole shard beside a part was accepted");
    (void)host.release(*handle);
}

} // namespace

int main() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err) || count == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    CUDA_CHECK(count_err);

    ninfer::DeviceContext device(0);
    PlannedPool planned = plan_pool(true);
    ninfer::DeviceArena arena(planned.bytes);
    q36::StateImageDevicePool pool({arena.base(), arena.capacity()}, planned.layout);

    expect(pool.slot_count() == 4, "StateImage slot count");
    expect(pool.linear().layer_count() == 2, "StateImage Linear Attention layer count");
    expect(pool.continuation_hidden_slot(0).dtype == ninfer::DType::BF16 &&
               pool.continuation_hidden_slot(0).ne[0] == 7,
           "StateImage continuation hidden geometry");
    expect(pool.dflash_local() != nullptr && pool.dflash_local()->layer_count() == 2 &&
               pool.dflash_local()->lane_capacity() == 4,
           "StateImage DFlash local geometry");
    const q36::StateImageDeviceSlotView complete = pool.slot_view(0);
    expect(complete.linear.size() == 1 && complete.linear.front().layers == 2 && complete.continuation_hidden.ne[0] == 7 &&
               complete.dflash_local && complete.dflash_local->layers == 2,
           "StateImage slot view exposes every fixed component");

    fill_slot(pool, 0, 0x11);
    fill_slot(pool, 1, 0x52);
    pool.copy_slot(0, 2, device.stream);
    device.synchronize();
    expect_slot(pool, 0, 0x11, "StateImage D2D source isolation");
    expect_slot(pool, 2, 0x11, "StateImage D2D complete destination");

    pool.zero_slot(1, device.stream);
    device.synchronize();
    expect_zero_slot(pool, 1, "StateImage zero complete destination");
    expect_slot(pool, 0, 0x11, "StateImage zero source isolation");

    test_host_roundtrip(false, device);
    test_host_roundtrip(true, device);
    test_host_roundtrip(true, device, true);
    test_segmented_roundtrip(false, device);
    test_segmented_roundtrip(true, device);
    test_parted_roundtrip();
    test_segmented_roundtrip(true, device, true);
    test_host_roundtrip(false, device, false, true);
    test_segmented_roundtrip(true, device, false, true);
    test_in_place_copy(device);

    return failures == 0 ? 0 : 1;
}
