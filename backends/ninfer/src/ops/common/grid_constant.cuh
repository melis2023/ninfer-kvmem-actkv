#pragma once

// Kernel parameters keep their grid-wide address on Volta and later. Pascal uses the ordinary
// by-value parameter because its device compiler rejects the annotation.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#    define NINFER_GRID_CONSTANT
#else
#    define NINFER_GRID_CONSTANT __grid_constant__
#endif
