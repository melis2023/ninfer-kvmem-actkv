ninfer_add_test(ninfer_muse_frontend_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_muse_frontend.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_core ninfer::json)

ninfer_add_test(ninfer_muse_kernels_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kernels.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_muse_kernels_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_op_oracle_options(ninfer_muse_kernels_test)

ninfer_add_test(ninfer_muse_rank_team_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_rank_team.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_muse_rank_team_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_muse_vision_kernels_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_kernels.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_muse_vision_kernels_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_op_oracle_options(ninfer_muse_vision_kernels_test)

ninfer_add_test(ninfer_muse_vision_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_real.cpp"
  LIBRARIES ninfer_model_runtime ninfer::json)
set_tests_properties(ninfer_muse_vision_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_muse_wide_decode_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_wide_decode_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_muse_wide_decode_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_muse_divided_head_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_divided_head_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_muse_divided_head_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_muse_shared_prompt_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_shared_prompt_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_muse_shared_prompt_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_muse_branches_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_branches_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_muse_branches_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_muse_int8_prompts_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_int8_prompts_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_muse_int8_prompts_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_muse_engine_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_real.cpp"
  LIBRARIES ninfer::engine ninfer::json ${NINFER_CUDART_TARGET})
set_tests_properties(ninfer_muse_engine_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_muse_lora_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lora_real.cpp"
  LIBRARIES ninfer::engine ${NINFER_CUDART_TARGET})
set_tests_properties(ninfer_muse_lora_real_test PROPERTIES SKIP_RETURN_CODE 77)
