target_sources(ninfer_model_loading PRIVATE "${CMAKE_CURRENT_LIST_DIR}/model.cpp")
target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/cpu_experts.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/executor.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/lora.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/kernels.cu"
  "${CMAKE_CURRENT_LIST_DIR}/experts.cu"
  "${CMAKE_CURRENT_LIST_DIR}/experts_e4m3.cu"
  "${CMAKE_CURRENT_LIST_DIR}/experts_i8.cu"
  "${CMAKE_CURRENT_LIST_DIR}/projection.cu"
  "${CMAKE_CURRENT_LIST_DIR}/recurrence.cu"
  "${CMAKE_CURRENT_LIST_DIR}/attention.cu")
target_link_libraries(ninfer_model_runtime PRIVATE ${NINFER_CUBLAS_TARGET})

# The CPU's expert rows are the GPU's bit for bit only without contraction (activation.h).
set(mistral5_cpu_flags "")
if(NOT MSVC)
  set(mistral5_cpu_flags -ffp-contract=off)
endif()
set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/cpu_experts.cpp"
  PROPERTIES COMPILE_OPTIONS "${mistral5_cpu_flags}")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  target_sources(ninfer_model_runtime PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/cpu_rows_avx2.cpp" "${CMAKE_CURRENT_LIST_DIR}/cpu_rows_avx512.cpp")
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/cpu_experts.cpp"
    PROPERTIES COMPILE_DEFINITIONS NINFER_CPU_EXPERT_X86=1)
  if(MSVC)
    set(mistral5_avx2 /arch:AVX2)
    set(mistral5_avx512 /arch:AVX512)
  else()
    set(mistral5_avx2 -mavx2 -mfma ${mistral5_cpu_flags})
    set(mistral5_avx512 ${mistral5_avx2} -mavx512f)
    list(APPEND mistral5_avx2 -mf16c)
  endif()
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/cpu_rows_avx2.cpp"
    PROPERTIES COMPILE_OPTIONS "${mistral5_avx2}")
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/cpu_rows_avx512.cpp"
    PROPERTIES COMPILE_OPTIONS "${mistral5_avx512}")
endif()
