# Immutable loading and mutable execution have separate compile owners.
add_library(ninfer_model_loading STATIC registry.cpp expert_parallel.cpp expert_pinning.cpp
                                         expert_banks.cpp)
ninfer_internal_includes(ninfer_model_loading)
target_link_libraries(ninfer_model_loading PUBLIC ninfer_artifact ninfer_text ninfer_ops)
if(WIN32)
  target_link_libraries(ninfer_model_loading PRIVATE onecore) # PrefetchVirtualMemory
endif()

add_library(ninfer_model_runtime STATIC)
ninfer_internal_includes(ninfer_model_runtime)
target_link_libraries(ninfer_model_runtime
  PUBLIC ninfer_model_loading ninfer_ops ninfer_runtime_support
  PRIVATE ninfer_media_decode ninfer_jinja
  PUBLIC kvmem)
target_sources(ninfer_model_runtime PRIVATE expert_profile.cpp divided_head.cpp
  sealed_sequences.cpp)

include(dexter/sources.cmake)
include(qwen3_5/loading_sources.cmake)
include(qwen3_5/frontend_sources.cmake)
include(qwen3_5/execution_sources.cmake)
include(qwen3_5/program_sources.cmake)
include(qwen4_exp/loading_sources.cmake)
include(gemma4/sources.cmake)
include(flint/sources.cmake)
include(deepseek_v41/sources.cmake)
include(hy4_flash/sources.cmake)
include(inkling2/sources.cmake)
include(dspine/sources.cmake)
include(muse_glimmer/sources.cmake)
include(dflash2/sources.cmake)
include(dflash/sources.cmake)
