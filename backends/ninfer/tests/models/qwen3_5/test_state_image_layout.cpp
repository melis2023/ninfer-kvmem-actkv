#include "core/layout.h"
#include "models/qwen3_5/state/state_image.h"

#include <cstdint>
#include <iostream>
#include <string_view>

namespace {

namespace q36 = ninfer::models::qwen3_5;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

q36::StateImageDeviceLayout plan(bool dflash, bool sealed = false) {
    q36::StateImageSpec spec{
        .linear =
            {
                .layers         = 2,
                .conv_channels  = 5,
                .conv_width     = 3,
                .value_heads    = 2,
                .value_head_dim = 4,
                .key_head_dim   = 3,
                .slot_count     = 2,
                .conv_dtype     = ninfer::DType::BF16,
            },
        .hidden = 7,
    };
    if (dflash) {
        spec.dflash_local =
            q36::DFlashLocalStateSpec{.layers = 2, .capacity = 17, .kv_heads = 2, .head_dim = 4};
    }
    if (sealed) {
        spec.sealed_edges = q36::SealedEdgeStateSpec{.layers = 3, .kv_heads = 4, .head_dim = 256};
    }
    ninfer::LayoutBuilder builder;
    return q36::plan_state_image_device_pool(builder, spec);
}

} // namespace

int main() {
    const q36::StateImageDeviceLayout common = plan(false);
    const auto common_work                   = q36::state_image_transfer_work(common.host);
    expect(common_work.payload_bytes == common.host.linear_conv.bytes +
                                            common.host.linear_recurrent.bytes +
                                            common.host.continuation_hidden.bytes,
           "common StateImage work payload includes layout padding");
    expect(common_work.copy_operations == 2 * common.host.spec.linear.layers + 1,
           "common StateImage work does not match physical CUDA copies");

    const q36::StateImageDeviceLayout dflash = plan(true);
    const auto full_work                     = q36::state_image_transfer_work(dflash.host);
    const auto local_work                    = q36::in_place_state_transfer_work(dflash.host);
    const std::uint64_t local_bytes =
        2ULL * dflash.host.dflash_local_layer_bytes * dflash.host.spec.dflash_local->layers;
    expect(local_work.payload_bytes == local_bytes &&
               local_work.copy_operations == 2 * dflash.host.spec.dflash_local->layers,
           "DFlash-local work does not match physical K/V layer copies");
    expect(full_work.payload_bytes == common_work.payload_bytes + local_work.payload_bytes &&
               full_work.copy_operations ==
                   common_work.copy_operations + local_work.copy_operations,
           "full DFlash StateImage work is not common plus local state");

    expect(q36::in_place_state_transfer_work(common.host).payload_bytes == 0,
           "a state without in-place parts has in-place work");

    // A sealed cache's edges: 64 rows of INT8 and a BF16 scale each, four pages a role and KV head.
    const q36::StateImageDeviceLayout sealed = plan(true, true);
    const auto sealed_work                   = q36::state_image_transfer_work(sealed.host);
    const auto in_place_work                 = q36::in_place_state_transfer_work(sealed.host);
    const std::uint64_t edge_bytes           = 3ULL * 2 * 4 * 4 * (64 * 256 + 64 * 2);
    expect(sealed.host.sealed_edges && sealed.host.sealed_edges->bytes == edge_bytes,
           "the sealed edges of a host image have another size");
    expect(in_place_work.payload_bytes == local_bytes + edge_bytes &&
               sealed_work.payload_bytes == full_work.payload_bytes + edge_bytes,
           "a fork's work does not count the sealed edges");

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
