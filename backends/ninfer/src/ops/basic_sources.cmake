if(NINFER_WINDOWS_KERNEL_DLL)
  # Both the GGML bridge and Ops use one device-tier probe and cache, and one store of installed
  # route profiles, in the DLL: the bridge's vector kernels read their schedules from the profiles.
  add_library(ninfer_device_tier OBJECT "${CMAKE_CURRENT_LIST_DIR}/common/device_tier.cu")
  ninfer_internal_includes(ninfer_device_tier)
  ninfer_cuda_archive(ninfer_device_tier)
  add_library(ninfer_device_route OBJECT
    "${CMAKE_CURRENT_LIST_DIR}/common/device_route.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/common/bf16_lt.cpp")
  ninfer_internal_includes(ninfer_device_route)
  target_link_libraries(ninfer_device_route PRIVATE ${NINFER_CUDART_TARGET} ${NINFER_CUBLAS_TARGET})
else()
  target_sources(ninfer_ops PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/common/device_route.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/common/bf16_lt.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/common/device_tier.cu")
endif()

target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/weight_input.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/add_bias.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/argmax.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/cast.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/causal_conv1d.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/embed_gather.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/gdn_gating.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/gelu.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/hadamard_transform.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/l2norm.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/layer_norm.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/logprob_topk.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/mtp_pack.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/mtp_round.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/speculative_round.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/paged_kv_window.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/position.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/prepare_ragged_prefix.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/prepare_masked_block.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/residual_add.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/rmsnorm.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/rmsnorm_pack_tail.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/rope.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/loop.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/sampling.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/scalar.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/scatter.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/sigmoid_gate_mul.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/silu_and_mul.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/steer_residual.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/readout_logprobs.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/target_logprobs.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/vision_pos_embed.cu"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/add_bias.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/argmax.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/cast.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/causal_conv1d_silu.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/embedding.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/gdn_gating.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/gelu.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/hadamard_transform.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/l2norm.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/layer_norm.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/logprob_topk.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/mtp_pack.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/mtp_round.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/speculative_round.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/paged_kv_window.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/position.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/prepare_ragged_prefix.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/prepare_masked_block.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/residual_add.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/rmsnorm.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/rmsnorm_pack_tail.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/rope.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/sampling.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/scalar.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/scatter.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/sigmoid_mul.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/rotation/hadamard_mix.cu"
  "${CMAKE_CURRENT_LIST_DIR}/hyper_connection/hyper_connection.cu"
  "${CMAKE_CURRENT_LIST_DIR}/hyper_connection/coded_read.cu"
  "${CMAKE_CURRENT_LIST_DIR}/hyper_connection/prompt_read.cu"
  "${CMAKE_CURRENT_LIST_DIR}/ple_inject/ple_inject.cu"
  "${CMAKE_CURRENT_LIST_DIR}/ple_inject/ngram_rows.cu"
  "${CMAKE_CURRENT_LIST_DIR}/qsa_indexer/qsa_indexer.cu"
  "${CMAKE_CURRENT_LIST_DIR}/sparse_attention/byte_attention.cu"
  "${CMAKE_CURRENT_LIST_DIR}/sparse_attention/sealed.cu"
  "${CMAKE_CURRENT_LIST_DIR}/sparse_attention/sparse_attention.cu"
  "${CMAKE_CURRENT_LIST_DIR}/sparse_attention/split.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kv_stream/kv_stream.cu"
  "${CMAKE_CURRENT_LIST_DIR}/moe_route/moe_route.cu"
  "${CMAKE_CURRENT_LIST_DIR}/moe_experts/dense_rows.cu"
  "${CMAKE_CURRENT_LIST_DIR}/moe_experts/stq_decode.cu"
  "${CMAKE_CURRENT_LIST_DIR}/moe_experts/stq_products.cu"
  "${CMAKE_CURRENT_LIST_DIR}/moe_experts/stq_rows.cu"
  "${CMAKE_CURRENT_LIST_DIR}/moe_experts/moe_experts_bf16.cu"
  "${CMAKE_CURRENT_LIST_DIR}/moe_experts/expert_sum.cu"
  "${CMAKE_CURRENT_LIST_DIR}/moe_experts/moe_experts_gguf.cu"
  "${CMAKE_CURRENT_LIST_DIR}/moe_experts/expert_rotation.cu"
  "${CMAKE_CURRENT_LIST_DIR}/moe_experts/moe_experts_nvfp4_tc.cu"
  "${CMAKE_CURRENT_LIST_DIR}/moe_experts/moe_latent_gguf.cu"
  "${CMAKE_CURRENT_LIST_DIR}/moe_experts/moe_expert_prefetch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/moe_experts/moe_experts_native.cu"
  "${CMAKE_CURRENT_LIST_DIR}/moe_experts/moe_expert_cpu.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/moe_experts/gguf_expert_cpu.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/moe_experts/stq_expert_cpu.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/loop.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/silu_mul.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/steer_residual.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/readout_logprobs.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/target_logprobs.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/vision_pos_embed.cpp"
)

# The GGUF CPU expert products read ggml's i-quant grids (ggml-common.h only) and reproduce the
# GPU's products bit for bit, so no compiler may fuse their multiplies and adds.
set(gguf_cpu_no_contract "")
if(NOT MSVC)
  set(gguf_cpu_no_contract "-ffp-contract=off")
endif()
set_source_files_properties(
  "${CMAKE_CURRENT_LIST_DIR}/moe_experts/gguf_expert_cpu.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/moe_experts/gguf_expert_cpu_avx2.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/moe_experts/gguf_expert_cpu_avx_vnni.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/moe_experts/gguf_expert_cpu_avx512_vnni.cpp"
  PROPERTIES INCLUDE_DIRECTORIES "${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src")
set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/moe_experts/gguf_expert_cpu.cpp"
  PROPERTIES COMPILE_OPTIONS "${gguf_cpu_no_contract}")
set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/moe_experts/stq_expert_cpu.cpp"
  PROPERTIES COMPILE_OPTIONS "${gguf_cpu_no_contract}")

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  set(cpu_expert_dir "${CMAKE_CURRENT_LIST_DIR}/moe_experts")
  target_sources(ninfer_ops PRIVATE
    "${cpu_expert_dir}/moe_expert_cpu_avx2.cpp"
    "${cpu_expert_dir}/moe_expert_cpu_avx512.cpp"
    "${cpu_expert_dir}/gguf_expert_cpu_avx.cpp"
    "${cpu_expert_dir}/gguf_expert_cpu_avx2.cpp"
    "${cpu_expert_dir}/gguf_expert_cpu_avx512_vnni.cpp"
    "${cpu_expert_dir}/stq_expert_cpu_avx2.cpp")
  # The GGUF rows' AVX-VNNI unit only where the compiler has the intrinsic (GCC 11, Clang 12).
  if(MSVC)
    set(gguf_cpu_avx_flags /arch:AVX)
    set(gguf_cpu_avx2_flags /arch:AVX2)
    set(gguf_cpu_avx_vnni_flags /arch:AVX2)
    set(gguf_cpu_avx512_vnni_flags /arch:AVX512)
  else()
    set(gguf_cpu_avx_flags -mavx -msse4.1 -mno-avx2 -mno-fma)
    set(gguf_cpu_avx2_flags -mavx2 -mfma -mf16c -ffp-contract=off)
    set(gguf_cpu_avx_vnni_flags ${gguf_cpu_avx2_flags} -mavxvnni)
    set(gguf_cpu_avx512_vnni_flags ${gguf_cpu_avx2_flags} -mavx512f -mavx512vl -mavx512vnni)
  endif()
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_FLAGS ${gguf_cpu_avx_vnni_flags})
  list(JOIN CMAKE_REQUIRED_FLAGS " " CMAKE_REQUIRED_FLAGS)
  check_cxx_source_compiles([=[
#include <immintrin.h>
int main() {
    const __m256i z = _mm256_setzero_si256();
    return _mm256_extract_epi32(_mm256_dpbusd_avx_epi32(z, z, z), 0);
}]=] NINFER_HAVE_AVX_VNNI_INTRINSICS)
  unset(CMAKE_REQUIRED_FLAGS)
  set(gguf_cpu_definitions NINFER_CPU_EXPERT_X86=1)
  if(NINFER_HAVE_AVX_VNNI_INTRINSICS)
    target_sources(ninfer_ops PRIVATE "${cpu_expert_dir}/gguf_expert_cpu_avx_vnni.cpp")
    set_source_files_properties("${cpu_expert_dir}/gguf_expert_cpu_avx_vnni.cpp"
      PROPERTIES COMPILE_OPTIONS "${gguf_cpu_avx_vnni_flags}" COMPILE_DEFINITIONS NINFER_CPU_EXPERT_X86=1)
    list(APPEND gguf_cpu_definitions NINFER_GGUF_CPU_AVX_VNNI_BUILT=1)
  endif()
  set_source_files_properties("${cpu_expert_dir}/moe_expert_cpu.cpp"
    PROPERTIES COMPILE_DEFINITIONS NINFER_CPU_EXPERT_X86=1)
  set_source_files_properties("${cpu_expert_dir}/gguf_expert_cpu.cpp"
    PROPERTIES COMPILE_DEFINITIONS "${gguf_cpu_definitions}")
  set_source_files_properties("${cpu_expert_dir}/gguf_expert_cpu_avx.cpp"
    PROPERTIES COMPILE_OPTIONS "${gguf_cpu_avx_flags};${gguf_cpu_no_contract}" COMPILE_DEFINITIONS NINFER_CPU_EXPERT_X86=1)
  set_source_files_properties("${cpu_expert_dir}/gguf_expert_cpu_avx2.cpp"
    PROPERTIES COMPILE_OPTIONS "${gguf_cpu_avx2_flags}" COMPILE_DEFINITIONS NINFER_CPU_EXPERT_X86=1)
  set_source_files_properties("${cpu_expert_dir}/stq_expert_cpu.cpp"
    PROPERTIES COMPILE_DEFINITIONS NINFER_CPU_EXPERT_X86=1)
  set_source_files_properties("${cpu_expert_dir}/stq_expert_cpu_avx2.cpp"
    PROPERTIES COMPILE_OPTIONS "${gguf_cpu_avx2_flags}" COMPILE_DEFINITIONS NINFER_CPU_EXPERT_X86=1)
  set_source_files_properties("${cpu_expert_dir}/gguf_expert_cpu_avx512_vnni.cpp"
    PROPERTIES COMPILE_OPTIONS "${gguf_cpu_avx512_vnni_flags}" COMPILE_DEFINITIONS NINFER_CPU_EXPERT_X86=1)
  if(MSVC)
    set_source_files_properties("${cpu_expert_dir}/moe_expert_cpu_avx2.cpp"
      PROPERTIES COMPILE_OPTIONS /arch:AVX2 COMPILE_DEFINITIONS NINFER_CPU_EXPERT_X86=1)
    set_source_files_properties("${cpu_expert_dir}/moe_expert_cpu_avx512.cpp"
      PROPERTIES COMPILE_OPTIONS /arch:AVX512 COMPILE_DEFINITIONS NINFER_CPU_EXPERT_X86=1)
  else()
    set_source_files_properties("${cpu_expert_dir}/moe_expert_cpu_avx2.cpp"
      PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c" COMPILE_DEFINITIONS NINFER_CPU_EXPERT_X86=1)
    set_source_files_properties("${cpu_expert_dir}/moe_expert_cpu_avx512.cpp"
      PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vnni;-mavx512dq;-mf16c;-mfma"
      COMPILE_DEFINITIONS NINFER_CPU_EXPERT_X86=1)
  endif()
endif()
