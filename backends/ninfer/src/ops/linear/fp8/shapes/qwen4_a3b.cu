// Qwen4-35B-A3B (Qwen4ExpForCausalLM, hidden 2048) registers its five projection shapes on both
// route tables: the GDN and sparse-attention output projections [2048,4096], the GDN q and k
// [2048,2048], the GDN v and z with the attention q and gate [4096,2048], the attention k and v
// [512,2048], and the vocabulary head [248320,2048].
//
// Before this registration every one of them ran the runtime-shape route, whose A8 arm is the
// unified TMA schedule: cp.async.bulk.tensor and its cluster barriers are Blackwell instructions,
// so an sm_89 card threw "FP8 A8 execution requires an sm_100a or sm_120a GPU" at the first call
// of 17 or more tokens -- an FP8 artifact of this model could not run a prompt on an RTX 40
// series. The T<17 decode calls ran the runtime route's A16 arm, which every card runs.
//
// The A8 arm here is the plain E4M3 m16n8k32 MMA route the legacy table's 27B shapes already run
// on sm_89 (shapes/n14336_k5120.cu), with the two schedules that card's measurements picked for
// those shapes: the 256-deep K tile through T=192 and the 128-token tile beyond. Those
// measurements belong to the 27B shapes; the A8/A16 crossover of these five is unmeasured, so
// the admission gate is the table-wide convention -- A8 from 17 tokens, the runtime route's own
// kFp8GeneralA8MinTokens -- until bench/ops/fp8_a8_schedule_bench.cu sweeps them on the card in
// question.
//
// The A16 arm is the runtime-shape route itself: a registered shape's A16 calls are the same
// launches the unregistered ones ran before, so decode (T<=16) and every A16 width keep their
// exact former behaviour. Both tables carry these entries; neither carries a tuned ladder of its
// own for these shapes, so the unified entries delegate to the same launches.
#include "ops/linear/fp8/fp8_shapes.h"
#include "ops/linear/fp8/fp8_shapes_unified.h"
#include "ops/linear/fp8/fp8_dispatch.h"
#include "ops/linear/fp8/fp8_launch.cuh"

namespace ninfer::ops::detail {
namespace {

template <class Geometry>
void launch_qwen4_a8(const Tensor& x, const Weight& weight, Tensor& out,
                     Fp8A8Workspace scratch, cudaStream_t stream) {
    if (x.ne[1] <= 192)
        launch_fp8_a8<Geometry, Fp8A8K256Schedule>(x, weight, out, scratch, stream);
    else
        launch_fp8_a8<Geometry, Fp8A8Tokens128Schedule>(x, weight, out, scratch, stream);
}

bool uses_qwen4_a8(std::int32_t, std::int32_t max_tokens) { return max_tokens >= 17; }

} // namespace

const Fp8LinearShape kFp8N2048K4096{2048, 4096, fp8_general_a16,
                                    launch_qwen4_a8<Fp8N2048K4096>, uses_qwen4_a8};
const Fp8LinearShape kFp8N2048K2048{2048, 2048, fp8_general_a16,
                                    launch_qwen4_a8<Fp8N2048K2048>, uses_qwen4_a8};
const Fp8LinearShape kFp8N4096K2048{4096, 2048, fp8_general_a16,
                                    launch_qwen4_a8<Fp8N4096K2048>, uses_qwen4_a8};
const Fp8LinearShape kFp8N512K2048{512, 2048, fp8_general_a16,
                                   launch_qwen4_a8<Fp8N512K2048>, uses_qwen4_a8};
const Fp8LinearShape kFp8N248320K2048{248320, 2048, fp8_general_a16,
                                      launch_qwen4_a8<Fp8N248320K2048>, uses_qwen4_a8};
} // namespace ninfer::ops::detail

namespace ninfer::ops::detail::unified {

const Fp8LinearShape kFp8N2048K4096{2048, 4096, fp8_general_a16,
                                    launch_qwen4_a8<Fp8N2048K4096>, uses_qwen4_a8};
const Fp8LinearShape kFp8N2048K2048{2048, 2048, fp8_general_a16,
                                    launch_qwen4_a8<Fp8N2048K2048>, uses_qwen4_a8};
const Fp8LinearShape kFp8N4096K2048{4096, 2048, fp8_general_a16,
                                    launch_qwen4_a8<Fp8N4096K2048>, uses_qwen4_a8};
const Fp8LinearShape kFp8N512K2048{512, 2048, fp8_general_a16,
                                   launch_qwen4_a8<Fp8N512K2048>, uses_qwen4_a8};
const Fp8LinearShape kFp8N248320K2048{248320, 2048, fp8_general_a16,
                                      launch_qwen4_a8<Fp8N248320K2048>, uses_qwen4_a8};
} // namespace ninfer::ops::detail::unified