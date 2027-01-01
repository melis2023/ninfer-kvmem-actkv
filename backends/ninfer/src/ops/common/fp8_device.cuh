#pragma once

// The vendor's FP8 types for device code that converts FP8 values. sm_89 and newer convert in one
// instruction, sm_86 in a software routine. In a build whose sm_86 code serves sm_89 cards, a unit
// that converts FP8 values therefore needs an sm_89 image of its own.

#include <cuda_fp8.h>

#if defined(NINFER_SM86_SERVES_SM89) && !defined(NINFER_SM89_IMAGE) && defined(__CUDA_ARCH__) &&   \
    __CUDA_ARCH__ == 860
#    error                                                                                         \
        "Add this unit to its target's ninfer_cuda_fp8_units() pattern (cmake/NinferTargets.cmake)"
#endif
