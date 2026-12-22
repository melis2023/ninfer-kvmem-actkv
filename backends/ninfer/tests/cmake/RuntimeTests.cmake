ninfer_add_test(ninfer_admission_policy_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_admission_policy.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_numerical_failure_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_numerical_failure.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_host_memory_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_host_memory.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_context_cost_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_context_cost.cpp"
  LIBRARIES ninfer_runtime_support ninfer::json)

ninfer_add_test(ninfer_prefill_pacing_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_prefill_pacing.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_checkpoint_recovery_impact_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../host/test_checkpoint_recovery_impact.cpp")

ninfer_add_test(ninfer_slot_spill_guard_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_slot_spill_guard.cpp")

ninfer_add_test(ninfer_worker_recovery_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_worker_recovery.cpp")

ninfer_add_test(ninfer_resource_manager_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_resource_manager.cpp"
  LIBRARIES ninfer_runtime_support)
# Bounds-checked containers: a slot read from the wrong catalogue (issue #39) aborts here instead of
# reading past the end of a vector.
if(NOT MSVC)
  target_compile_definitions(ninfer_resource_manager_test PRIVATE
    _GLIBCXX_ASSERTIONS _LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_FAST)
endif()

ninfer_add_test(ninfer_kv_capacity_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_kv_capacity.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_device_profile_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_device_profile.cpp"
  LIBRARIES ninfer_runtime_support ninfer_calibration)

ninfer_add_test(ninfer_context_cache_defaults_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_context_cache_defaults.cpp"
  LIBRARIES ninfer_engine ninfer_core ninfer::json)

ninfer_add_test(ninfer_sampling_defaults_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_sampling_defaults.cpp"
  LIBRARIES ninfer_engine ninfer_core)

ninfer_add_test(ninfer_prefix_cache_index_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_prefix_cache_index.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_context_image_store_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_context_image_store.cpp"
  LIBRARIES ninfer_engine ninfer_core)
set_tests_properties(ninfer_context_image_store_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_effective_thinking_budget_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_effective_thinking_budget.cpp")

ninfer_add_test(ninfer_kv_page_admission_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_kv_page_admission.cpp")

ninfer_add_test(ninfer_shared_context_admission_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_shared_context_admission.cpp")

ninfer_add_test(ninfer_engine_logprobs_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_engine_logprobs_real.cpp"
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_engine_logprobs_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_prompt_scores_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_prompt_scores.cpp"
  LIBRARIES ninfer_runtime_support)
set_tests_properties(ninfer_prompt_scores_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_engine_stop_string_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_engine_stop_string_real.cpp"
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_engine_stop_string_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_engine_session_digest_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_engine_session_digest_real.cpp"
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_engine_session_digest_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_engine_departure_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_engine_departure_real.cpp"
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_engine_departure_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_engine_first_token_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_engine_first_token_real.cpp"
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_engine_first_token_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_engine_auto_spec_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_engine_auto_spec_real.cpp"
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_engine_auto_spec_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_engine_kv_page_pool_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_engine_kv_page_pool_real.cpp"
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_engine_kv_page_pool_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_engine_bad_words_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_engine_bad_words_real.cpp"
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_engine_bad_words_real_test PROPERTIES SKIP_RETURN_CODE 77)
