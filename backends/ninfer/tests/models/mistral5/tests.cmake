ninfer_add_op_test(ninfer_mistral5_kernels_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kernels.cpp" "${CMAKE_CURRENT_LIST_DIR}/test_fp8_rows.cu"
  LIBRARIES ninfer_model_runtime)

ninfer_add_op_test(ninfer_mistral5_gguf_experts_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gguf_experts.cpp"
  LIBRARIES ninfer_model_runtime)

ninfer_add_test(ninfer_mistral5_lora_loader_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lora_loader.cpp"
  LIBRARIES ninfer_engine ninfer_core ninfer::json)

ninfer_add_test(ninfer_mistral5_frontend_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mistral5_frontend.cpp"
  LIBRARIES ninfer_engine ninfer_core ninfer_text ninfer::json)

ninfer_add_test(ninfer_mistral5_tekken_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tekken.cpp"
  LIBRARIES ninfer_engine ninfer_core ninfer_text ninfer::json)

ninfer_add_test(ninfer_mistral5_wide_decode_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_wide_decode_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_mistral5_wide_decode_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_mistral5_shared_prompt_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_shared_prompt_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_mistral5_shared_prompt_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_mistral5_branches_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_branches_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_mistral5_branches_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_mistral5_engine_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_real.cpp"
  LIBRARIES ninfer::engine ninfer::json)
set_tests_properties(ninfer_mistral5_engine_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_mistral5_prompt_span_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prompt_span_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_mistral5_prompt_span_real_test PROPERTIES SKIP_RETURN_CODE 77)
