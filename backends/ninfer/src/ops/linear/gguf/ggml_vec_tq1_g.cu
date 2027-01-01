// Vector product and slice-dequantize explicit instantiations for Loyal Puli's TQ1_G, kept in
// their own translation unit (without the MoE instantiations of NINFER_GGUF_VECTOR_INSTANCE).

#include "ggml_bridge_vec.cuh"

namespace ninfer::ops::gguf::detail {

template void vec_launch<GGML_TYPE_TQ1_G>(const VecJobs&, int, bool, cudaStream_t);
NINFER_GGUF_SLICE_DEQUANTIZE_INSTANCE(GGML_TYPE_TQ1_G, half);
NINFER_GGUF_SLICE_DEQUANTIZE_INSTANCE(GGML_TYPE_TQ1_G, __nv_bfloat16);
NINFER_GGUF_SLICE_DEQUANTIZE_INSTANCE(GGML_TYPE_TQ1_G, float);

} // namespace ninfer::ops::gguf::detail
