// TQ2_T's routed-expert matrix product, in its own unit so the heavy template builds in parallel with
// the others.
#include "ggml_bridge_mmq.cuh"

NINFER_GGUF_MOE_MATRIX_INSTANCE(GGML_TYPE_TQ2_T);
