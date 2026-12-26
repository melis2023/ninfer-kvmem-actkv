# The maintained chat templates ship inside the binary, for artifacts that store an official text or
# an earlier state of the converter's own.
ninfer_text_literals(NINFER_QWEN3_6_TEMPLATE
  "${PROJECT_SOURCE_DIR}/tools/chat_templates/qwen3_6.jinja")
ninfer_text_literals(NINFER_QWEN3_8_TEMPLATE
  "${PROJECT_SOURCE_DIR}/tools/chat_templates/qwen3_8.jinja")
ninfer_text_literals(NINFER_DEEPSEEK_V41_TEMPLATE
  "${PROJECT_SOURCE_DIR}/tools/convert/templates/deepseek_v41/chat_template.jinja")
configure_file("${CMAKE_CURRENT_LIST_DIR}/frontend/maintained_template.cpp.in"
  "${CMAKE_CURRENT_BINARY_DIR}/qwen3_5/frontend/maintained_template.cpp" @ONLY NEWLINE_STYLE LF)

target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}/qwen3_5/frontend/maintained_template.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/frontend.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/output_session.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/reasoning_loop.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/chat_template.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/prompt_layout.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/digest.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/graft.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/steering.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/processor.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/media_cache.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/tool_call_parser.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/flint_output.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/deepseek_output.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/gemma_output.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/hy4_output.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/inkling_output.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/mistral5_output.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/muse_output.cpp"
)
