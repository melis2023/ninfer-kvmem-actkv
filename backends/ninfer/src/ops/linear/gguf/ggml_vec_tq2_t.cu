// TQ2_T's routed-expert vector products, in their own unit so they build in parallel with the others.
#include "ggml_bridge_vec.cuh"

NINFER_GGUF_MOE_VECTOR_INSTANCE(GGML_TYPE_TQ2_T);
NINFER_GGUF_SM70_MATRIX_INSTANCE(GGML_TYPE_TQ2_T);
