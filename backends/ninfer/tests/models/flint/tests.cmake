ninfer_add_test(ninfer_flint_kernels_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kernels.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_flint_kernels_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_flint_branches_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_branches_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_flint_branches_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_flint_kv_planes_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kv_planes.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_flint_kv_planes_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_flint_wide_decode_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_wide_decode_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_flint_wide_decode_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_flint_shared_prompt_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_shared_prompt_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_flint_shared_prompt_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_flint_prompt_span_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prompt_span_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_flint_prompt_span_real_test PROPERTIES SKIP_RETURN_CODE 77)
