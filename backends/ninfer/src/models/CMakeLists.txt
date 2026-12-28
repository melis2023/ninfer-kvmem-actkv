# Immutable loading and mutable execution have separate compile owners.
add_library(ninfer_model_loading STATIC registry.cpp expert_parallel.cpp expert_banks.cpp
  expert_pinning.cpp expert_profile.cpp proposal_rows.cpp)
ninfer_internal_includes(ninfer_model_loading)
target_link_libraries(ninfer_model_loading PUBLIC ninfer_artifact ninfer_text ninfer_ops)
if(WIN32)
  target_link_libraries(ninfer_model_loading PRIVATE onecore) # PrefetchVirtualMemory
endif()

add_library(ninfer_model_runtime STATIC)
ninfer_internal_includes(ninfer_model_runtime)
ninfer_cuda_archive(ninfer_model_runtime)
target_link_libraries(ninfer_model_runtime
  PUBLIC ninfer_model_loading ninfer_ops ninfer_runtime_support
  PUBLIC ninfer_model_loading ninfer_ops ninfer_runtime_support kvmem
  PRIVATE ninfer_media_decode ninfer_jinja)
target_sources(ninfer_model_runtime PRIVATE divided_head.cpp kv_page_pool.cpp sealed_sequences.cpp
  direction.cpp direction.cu stq_experts.cpp tower_matrix.cpp weight_read_ahead.cpp)

include(dexter/sources.cmake)
include(qwen3_5/loading_sources.cmake)
include(qwen3_5/frontend_sources.cmake)
include(qwen3_5/execution_sources.cmake)
include(qwen3_5/program_sources.cmake)
include(qwen4_exp/loading_sources.cmake)
include(gemma4/sources.cmake)
include(flint/sources.cmake)
include(mistral5/sources.cmake)
include(deepseek_v41/sources.cmake)
include(hy4_flash/sources.cmake)
include(inkling2/sources.cmake)
include(muse_glimmer/sources.cmake)
include(dexter/sources.cmake)
include(dspine/sources.cmake)
include(muse_glimmer/sources.cmake)
include(dflash2/sources.cmake)
include(dflash/sources.cmake)
ninfer_cuda_fp8_units(ninfer_model_runtime
  "/((deepseek_v41|flint|gemma4|hy4_flash|inkling2|muse_glimmer)/(kernels|kv_kernels|kv_planes)|mistral5/(attention|experts_e4m3|kernels|projection))\\.cu$")
