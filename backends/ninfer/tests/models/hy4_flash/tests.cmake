ninfer_add_test(ninfer_hy4_flash_kernels_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kernels.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_flash_kernels_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_hy4_flash_frontend_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend.cpp"
  LIBRARIES ninfer_model_runtime)

ninfer_add_test(ninfer_hy4_flash_prompt_staging_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prompt_staging_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_flash_prompt_staging_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_hy4_flash_cached_experts_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_cached_experts_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_flash_cached_experts_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_hy4_flash_prompt_span_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prompt_span_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_flash_prompt_span_real_test PROPERTIES SKIP_RETURN_CODE 77)
