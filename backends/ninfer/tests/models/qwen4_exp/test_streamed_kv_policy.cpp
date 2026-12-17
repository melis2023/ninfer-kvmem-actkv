#include "models/qwen4_exp/streamed_kv_policy.h"

#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>

using namespace ninfer;
using namespace ninfer::models::qwen4_exp;

int main() {
    int failures = 0;
    auto check = [&](bool yes, const char* label) {
        if (!yes) { std::cerr << "FAIL: " << label << '\n'; ++failures; }
    };
    const auto resident = [](std::optional<std::uint32_t> requested, bool tensor_parallel,
                             ExpertResidency experts,
                             KvCacheStorage storage = KvCacheStorage::BFloat16) {
        return resident_positions(requested, tensor_parallel, experts, storage);
    };
    check(resident({}, true, ExpertResidency::Device) == 0, "TP auto keeps all");
    check(resident({}, true, ExpertResidency::Host) == 0, "TP auto never streams");
    check(resident({}, false, ExpertResidency::Host) == kDefaultKvResidentPositions,
          "single device host expert default");
    check(resident(0, true, ExpertResidency::Device) == 0, "explicit all");
    check(resident(32768, true, ExpertResidency::Device) == 32768, "numeric option");
    check(resident({}, false, ExpertResidency::Host, KvCacheStorage::SealedK4V4) == 0,
          "a sealed KV cache stays on the device");
    try {
        (void)resident(32768, false, ExpertResidency::Host, KvCacheStorage::SealedK4V4);
        check(false, "a sealed KV cache does not stream");
    } catch (const std::invalid_argument&) {}
    check(streamed_slots(32768, 65536, 3) == 8192, "numeric pool size");
    check(streamed_slots(1, 65536, 3) == 1539, "MTP minimum");
    check(streamed_slots(32765, 65536, 3) == 8192, "round up");
    check(streamed_slots(65535, 65536, 3) == 0, "rounded all");
    check(streamed_slots(std::numeric_limits<std::uint32_t>::max(), 65536, 3) == 0,
          "large numeric value does not overflow");
    check(streamed_slots(0, 65536, 3) == 0, "all");
    TextConfig c;
    c.hidden_size = 2048; c.num_attention_heads = 16; c.num_key_value_heads = 2;
    c.head_dim = 256; c.indexer_compress_ratio = 4; c.indexer_budget = 2048;
    ExecutorOptions o;
    o.kv_cache = KvCacheStorage::Int8Group64;
    o.draft_tokens = 2;
    auto valid = [&](const TextConfig& shape, const ExecutorOptions& opts, std::size_t ranks,
                     ExpertResidency experts) {
        try { validate_tensor_streaming(shape, opts, ranks, experts); return true; }
        catch (const std::invalid_argument&) { return false; }
    };
    auto expect = [&](const TextConfig& shape, const ExecutorOptions& opts, bool yes,
                      const char* label) {
        check(valid(shape, opts, 2, ExpertResidency::Device) == yes, label);
    };
    expect(c, o, true, "A3B");
    auto flash = c; flash.hidden_size = 2560; flash.num_attention_heads = 24;
    expect(flash, o, false, "Flash-Next not model-qualified");
    auto bad = c; bad.ffn = FfnKind::Dense; expect(bad, o, false, "dense");
    bad = c; bad.latent_moe.emplace(); expect(bad, o, false, "latent");
    bad = c; bad.loop.emplace(); expect(bad, o, false, "loop");
    bad = c; bad.num_key_value_heads = 4; expect(bad, o, false, "KV geometry");
    bad = c; bad.indexer_compress_ratio = 8; expect(bad, o, false, "block geometry");
    auto opts = o; opts.sequences = 2; expect(c, opts, false, "multiple sequences");
    opts = o; opts.kv_cache = KvCacheStorage::BFloat16; expect(c, opts, false, "BF16");
    opts = o; opts.dflash2 = true; expect(c, opts, false, "DFlash2");
    opts = o; opts.dspine = true; expect(c, opts, false, "DSpine");
    opts = o; opts.lookup_tokens = 2; expect(c, opts, false, "lookup");
    opts = o; opts.sampled_drafts = true; expect(c, opts, false, "sampled drafts");
    opts = o; opts.draft_tokens = 0; expect(c, opts, true, "plain decode");
    opts = o; opts.draft_tokens = 15; expect(c, opts, true, "maximum MTP width");
    opts.draft_tokens = 16; expect(c, opts, false, "too wide");
    check(!valid(c, o, 3, ExpertResidency::Device), "three ranks rejected");
    check(!valid(c, o, 2, ExpertResidency::Host), "host experts rejected");
    std::cout << (failures ? "FAIL" : "PASS") << " streamed KV policy\n";
    return failures ? 1 : 0;
}
