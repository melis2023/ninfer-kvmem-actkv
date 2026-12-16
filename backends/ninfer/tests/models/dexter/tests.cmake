ninfer_add_test(ninfer_dexter_host_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_host.cpp"
  LIBRARIES ninfer_model_runtime)

ninfer_add_test(ninfer_dexter_kernels_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kernels.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_dexter_kernels_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_op_oracle_options(ninfer_dexter_kernels_test)

ninfer_add_test(ninfer_dexter_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_real.cpp"
  LIBRARIES ninfer_model_runtime ninfer::json)
set_tests_properties(ninfer_dexter_real_test PROPERTIES SKIP_RETURN_CODE 77)
