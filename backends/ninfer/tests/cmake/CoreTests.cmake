# This target deliberately receives no src/, CUDA, artifact, kernel, or target
# include root. It proves that the public product headers stand alone.
add_executable(ninfer_public_api_test "${CMAKE_CURRENT_LIST_DIR}/../test_public_api.cpp")
target_include_directories(ninfer_public_api_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
# It links the public Engine, as a consumer does, for the out-of-line definitions the options
# own (PrefixCacheSaveControl).
target_link_libraries(ninfer_public_api_test PRIVATE ninfer::engine)
add_test(NAME ninfer_public_api_test COMMAND ninfer_public_api_test)

ninfer_add_test(ninfer_wide_math_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_wide_math.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_multi_gpu_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_multi_gpu.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/../test_stage_plan.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/../test_tensor_split.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/../test_peer_preflight.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/../test_gpu_socket.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/../test_kv_cache_ranks.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/../test_stage_link.cu"
          "${CMAKE_CURRENT_LIST_DIR}/../test_tensor_parallel.cu"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_io_priority_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_io_priority.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_arena_ranks_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_arena_ranks.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_host_kv_clamp_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../host/test_host_kv_clamp.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_device_buffer_visibility_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_device_buffer_visibility.cu"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_expert_tier_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_expert_tier.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_expert_map_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_expert_map.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_expert_delivery_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_expert_delivery.cu"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_vmm_graph_remap_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_vmm_graph_remap.cu"
  LIBRARIES ninfer_core CUDA::cuda_driver)

ninfer_add_test(ninfer_evictable_kv_pool_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_evictable_kv_pool.cu"
  LIBRARIES ninfer_core CUDA::cuda_driver)

ninfer_add_test(ninfer_evictable_weight_pool_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_evictable_weight_pool.cu"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_suspend_memory_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_suspend_memory.cu"
  LIBRARIES ninfer_core CUDA::cuda_driver)

set_tests_properties(
  ninfer_arena_ranks_test
  ninfer_device_buffer_visibility_test
  ninfer_suspend_memory_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_disk_kv_store_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_disk_kv_store.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_snapshot_file_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_snapshot_file.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_file_read_pool_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_file_read_pool.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_file_read_queue_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_file_read_queue.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_expert_direct_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_expert_direct.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_disk_kv_bridge_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_disk_kv_bridge.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_device_test       SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_device.cu"
  LIBRARIES ninfer_ops)

# Forks a child per case; a child the watch fails to end hangs until the timeout.
ninfer_add_test(ninfer_device_wait_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_device_wait.cu"
  LIBRARIES ninfer_core)
set_tests_properties(ninfer_device_wait_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120
  ENVIRONMENT_MODIFICATION "NINFER_DEVICE_STALL_SECONDS=unset:")

set_tests_properties(ninfer_device_test PROPERTIES
  ENVIRONMENT_MODIFICATION "NINFER_CUDA_SYNC=unset:")
ninfer_bundle_command(device_test_command ninfer_tests ninfer_device_test)
set(sync_modes spin blocking yield auto)
set(sync_flags 1 4 2 0)
foreach(mode flags IN ZIP_LISTS sync_modes sync_flags)
  add_test(NAME ninfer_device_sync_${mode}_test COMMAND ${device_test_command} ${flags})
  set_tests_properties(ninfer_device_sync_${mode}_test PROPERTIES
    ENVIRONMENT "NINFER_CUDA_SYNC=${mode}" SKIP_RETURN_CODE 77)
endforeach()
add_test(NAME ninfer_device_sync_invalid_test COMMAND ${device_test_command} --invalid-sync)
set_tests_properties(ninfer_device_sync_invalid_test PROPERTIES
  ENVIRONMENT "NINFER_CUDA_SYNC=invalid")
# Two devices; a process of its own, since every other case makes device 0 current first.
add_test(NAME ninfer_device_new_thread_binding_test
  COMMAND ${device_test_command} --new-thread-binding)
set_tests_properties(ninfer_device_new_thread_binding_test PROPERTIES SKIP_RETURN_CODE 77)

# A present-but-empty NINFER_CUDA_SYNC is only reachable through CTest's ENVIRONMENT property on
# POSIX. On Windows, CTest sets test-process environment variables the way `_putenv` /
# SetEnvironmentVariable does: an empty value deletes the variable, so the child sees it unset
# rather than empty-and-invalid. There is no Windows-side way to express "set to empty" here.
if(NOT WIN32)
  add_test(NAME ninfer_device_sync_empty_test COMMAND ${device_test_command} --invalid-sync)
  set_tests_properties(ninfer_device_sync_empty_test PROPERTIES
    ENVIRONMENT "NINFER_CUDA_SYNC=")
endif()

ninfer_add_test(ninfer_decode_graph_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_decode_graph.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_tensor_test       SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_tensor.cpp"
  LIBRARIES ninfer_core)

# Keep the registration and allocation failure cases local to this executable.
ninfer_add_test(ninfer_arena_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_arena.cpp"
  LIBRARIES ninfer_core)
if(NOT MSVC)
  target_compile_definitions(ninfer_arena_test PRIVATE NINFER_TEST_LINK_WRAP=1)
  target_link_options(ninfer_arena_test PRIVATE
    "LINKER:--wrap=cudaHostRegister"
    "LINKER:--wrap=cudaHostAlloc")
endif()

ninfer_add_test(ninfer_layout_test       SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_layout.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_materialization_budget_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_materialization_budget.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_kv_cache_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_kv_cache.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_device_readback_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_device_readback.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_state_store_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_state_store.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_gdn_replay_records_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_gdn_replay_records.cpp"
  LIBRARIES ninfer_core)

set_tests_properties(
  ninfer_device_test
  ninfer_decode_graph_test
  ninfer_arena_test
  ninfer_kv_cache_test
  ninfer_device_readback_test
  ninfer_state_store_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_host_timing_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_host_timing.cpp"
  LIBRARIES ninfer_core)

# Standalone: the chat-template test runs it as an executable path.
ninfer_add_test(ninfer_jinja_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_jinja.cpp"
  LIBRARIES ninfer_jinja ninfer_text ninfer::json)

add_test(NAME ninfer_chat_templates_test
  COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/text/test_chat_templates.py
          $<TARGET_FILE:ninfer_jinja_test>)

ninfer_add_test(ninfer_structured_output_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_structured_output.cpp"
  LIBRARIES ninfer_text ninfer::json)

ninfer_add_test(ninfer_exact_json_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_exact_json.cpp"
  LIBRARIES ninfer_text ninfer::json)

ninfer_add_test(ninfer_bad_words_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_bad_words.cpp"
  LIBRARIES ninfer_text)

ninfer_add_test(ninfer_banned_scripts_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_banned_scripts.cpp"
  LIBRARIES ninfer_text)

ninfer_add_test(ninfer_unicode_scalar_output_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_unicode_scalar_output.cpp"
  LIBRARIES ninfer_text ninfer::json)

ninfer_add_test(ninfer_nfc_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_nfc.cpp"
  LIBRARIES ninfer_text)
target_include_directories(ninfer_nfc_test PRIVATE ${PROJECT_SOURCE_DIR}/third_party)

add_executable(ninfer_native_schema_probe "${CMAKE_CURRENT_LIST_DIR}/../text/native_schema_probe.cpp")
target_link_libraries(ninfer_native_schema_probe PRIVATE ninfer_text ninfer::json)
ninfer_test_includes(ninfer_native_schema_probe)

add_executable(ninfer_schema_normalization_probe "${CMAKE_CURRENT_LIST_DIR}/../text/schema_normalization_probe.cpp")
ninfer_test_includes(ninfer_schema_normalization_probe)
target_link_libraries(ninfer_schema_normalization_probe PRIVATE ninfer_text ninfer::json)

ninfer_add_test(ninfer_unique_strings_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_unique_strings.cpp"
  LIBRARIES ninfer_text ninfer::json)

ninfer_add_test(ninfer_structured_unique_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_structured_unique.cpp"
  LIBRARIES ninfer_text ninfer::json)

ninfer_add_test(ninfer_unique_strings_masks_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_unique_strings_masks.cpp"
  LIBRARIES ninfer_text ninfer::json)
