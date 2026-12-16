#pragma once
#include "ops/linear/fp8/fp8_shapes.h"

// Upstream's FP8 shape tables over the unified templates (shapes/*_unified.cu).
namespace ninfer::ops::detail::unified {
extern const Fp8LinearShape kFp8N14336K5120;
extern const Fp8LinearShape kFp8N16384K5120;
extern const Fp8LinearShape kFp8N34816K5120;
extern const Fp8LinearShape kFp8N5120K6144;
extern const Fp8LinearShape kFp8N5120K17408;
extern const Fp8LinearShape kFp8N248320K5120;
// The Qwen4-35B-A3B shapes delegate to the same launches as their legacy entries
// (shapes/qwen4_a3b.cu): no tuned unified ladder of their own.
extern const Fp8LinearShape kFp8N2048K4096;
extern const Fp8LinearShape kFp8N2048K2048;
extern const Fp8LinearShape kFp8N4096K2048;
extern const Fp8LinearShape kFp8N512K2048;
extern const Fp8LinearShape kFp8N248320K2048;
} // namespace ninfer::ops::detail::unified
