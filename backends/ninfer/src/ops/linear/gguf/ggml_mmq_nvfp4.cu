// The integer tensor-core product for one block type, in its own unit so the heavy template builds
// in parallel with the others; NVFP4's routed experts also take NVFP4 activations on the FP4 tensor
// cores of the 120a code (gguf::moe_matrix_fp4).
#include "ggml_bridge_mmq.cuh"

NINFER_GGUF_MATRIX_INSTANCE(GGML_TYPE_NVFP4);
NINFER_GGUF_MOE_MATRIX_PREC_INSTANCE(GGML_TYPE_NVFP4, GGML_PREC_Q4);
