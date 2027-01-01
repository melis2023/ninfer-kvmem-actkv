// T3_2's routed-expert vector products, in their own unit so they build in parallel with the
// others.
#include "ggml_bridge_vec.cuh"

NINFER_GGUF_MOE_VECTOR_INSTANCE(GGML_TYPE_T3_2);
NINFER_GGUF_SM70_MATRIX_INSTANCE(GGML_TYPE_T3_2);
