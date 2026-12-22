#pragma once
#include "ops/common/device_limits.h"
#include "ops/linear/nvfp4/nvfp4_schedule.cuh"

namespace ninfer::ops::detail::unified {
template <int Tokens, int Warps, int Stages, int RowTiles = 1, int MinBlocks = 4>
using Nvfp4SlicedInstance = Nvfp4A16SlicedKMmaSchedule<
    Warps, Tokens,
    MinBlocks,
    Cache::ca, Cache::cg, Nvfp4ActivationStage::PaddedZero, Stages, RowTiles>;
} // namespace ninfer::ops::detail::unified
