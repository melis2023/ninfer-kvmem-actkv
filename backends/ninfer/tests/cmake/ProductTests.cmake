ninfer_add_test(ninfer_media_decode_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_media_decode.cpp"
  LIBRARIES ninfer_media_decode)

ninfer_add_test(ninfer_prompt_input_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_prompt_input.cpp"
  LIBRARIES ninfer_product_prompt_input)

ninfer_add_test(ninfer_pretty_logging_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_pretty_logging.cpp"
  LIBRARIES ninfer_product_logging ninfer_media_decode)

# Stable per-statistic console colouring (product/log_colour): family classification of the
# operational line prefixes and clause-aware colouring of the pretty stats format.
ninfer_add_test(ninfer_log_colour_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_log_colour.cpp")

ninfer_add_test(ninfer_perplexity_evaluation_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_perplexity_evaluation.cpp"
          ${PROJECT_SOURCE_DIR}/apps/perplexity/evaluation.cpp
  LIBRARIES ninfer_core)

target_include_directories(ninfer_perplexity_evaluation_test PRIVATE
  ${PROJECT_SOURCE_DIR}/apps/perplexity)

# Launch configuration files (--config): format, entry translation and option layers.
ninfer_add_test(ninfer_launch_config_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_launch_config.cpp"
  LIBRARIES ninfer_product_launch_config)

# Artifacts named by their Hugging Face repository (product/hub): references, the cache's
# location and the cache-only resolution; downloads need the network and are not tested here.
ninfer_add_test(ninfer_hub_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_hub.cpp"
  LIBRARIES ninfer_product_hub ninfer::httplib)

ninfer_add_test(ninfer_cli_options_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_cli_options.cpp" ${PROJECT_SOURCE_DIR}/apps/cli/options.cpp
  LIBRARIES ninfer_runtime_support ninfer_product_logging ninfer_product_launch_config ninfer_text)

target_include_directories(ninfer_cli_options_test PRIVATE ${PROJECT_SOURCE_DIR}/apps/cli)

ninfer_add_test(ninfer_slot_files_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_slot_files.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_openai_schema_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_openai_schema.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_openai_responses_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_openai_responses.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_openai_responses_store_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_openai_responses_store.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_anthropic_schema_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_anthropic_schema.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_mcp_proxy_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_mcp_proxy.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_serve_options_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_serve_options.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_model_registry_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_model_registry.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_text_completion_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_text_completion.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_rerank_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_rerank.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_systemone_transport_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_systemone_transport.cpp"
  LIBRARIES ninfer_serve ${NINFER_SYSTEMONE_ZSTD_TARGET} Threads::Threads)

ninfer_add_test(ninfer_systemone_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_systemone.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_decision_budget_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_decision_budget.cpp"
  LIBRARIES ninfer_serve Threads::Threads)

ninfer_add_test(ninfer_decide_http_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_decide_http.cpp"
  LIBRARIES ninfer_serve Threads::Threads)

ninfer_add_test(ninfer_branch_memo_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_branch_memo.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_serve_metrics_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_serve_metrics.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_prefix_trace_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_prefix_trace.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_request_log_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_request_log.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_rope_scaling_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_rope_scaling.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_load_report_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_load_report.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_console_stats_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_console_stats.cpp"
  LIBRARIES ninfer_serve ninfer_product_logging)

ninfer_add_test(ninfer_answer_now_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_answer_now.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_stop_control_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_stop_control.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_dexter_protocol_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_dexter_protocol.cpp"
  LIBRARIES ninfer_serve ninfer::json)

ninfer_add_test(ninfer_http_error_handler_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_error_handler.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_http_routes_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_routes.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_http_transport_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_transport.cpp"
  LIBRARIES ninfer_serve)

# The media fetcher against a local HTTP server, and the --media-urls serving policy.
ninfer_add_test(ninfer_media_acquire_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_media_acquire.cpp"
  LIBRARIES ninfer_serve ninfer_media_acquire)
