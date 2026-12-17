// ninfer::ops - host launcher of kv_cache_seal.
#include "ninfer/ops/kv_cache_seal.h"

#include "ops/kv_cache/sealed/format.h"
#include "ops/kv_cache/sealed/launch.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace ninfer::ops {

void kv_cache_seal(std::span<const SealedKVPage> pages, KvCacheStorage storage,
                   std::int32_t head_dim, std::int32_t kv_heads, cudaStream_t stream,
                   SealedKVReader reader) {
    if (!kv_storage_sealed(storage) || (head_dim != 256 && head_dim != 128) || kv_heads <= 0) {
        throw std::invalid_argument("kv_cache_seal: unsupported cache");
    }
    const sealed::Format format = sealed::format_of(
        storage, reader == SealedKVReader::SelectedBlocks ? sealed::ValueOrder::Runs
                                                          : sealed::ValueOrder::Fragments);
    const std::int64_t stride = sealed_kv_edge_role_bytes(head_dim, 1);
    for (std::size_t begin = 0; begin < pages.size(); begin += sealed::kSealJobs) {
        const auto part =
            pages.subspan(begin, std::min<std::size_t>(sealed::kSealJobs, pages.size() - begin));
        for (const bool values : {false, true}) {
            std::array<sealed::SealJob, sealed::kSealJobs> jobs{};
            for (std::size_t i = 0; i < part.size(); ++i) {
                jobs[i] = {.source      = values ? part[i].value_edges : part[i].key_edges,
                           .destination = values ? part[i].value_page : part[i].key_page};
                if (jobs[i].source == nullptr || jobs[i].destination == nullptr) {
                    throw std::invalid_argument("kv_cache_seal: a page has no bytes");
                }
            }
            sealed::launch_seal(jobs.data(), static_cast<std::int32_t>(part.size()), values, format,
                                head_dim, kv_heads, stride, stream);
        }
    }
}

} // namespace ninfer::ops
