# The portable launcher reads the same model catalog before it loads a CUDA backend.
add_library(ninfer_model_catalog STATIC model_catalog.cpp)
ninfer_internal_includes(ninfer_model_catalog)
target_link_libraries(ninfer_model_catalog PUBLIC ninfer_product_launch_config)

add_library(ninfer_serve STATIC
  http_transport.cpp
  console_log.cpp
  request_validation.cpp
  structured_output.cpp
  openai_chat_request.cpp
  openai_chat_response.cpp
  openai_chat_http.cpp
  text_completion.cpp
  rerank.cpp
  systemone.cpp
  systemone_transport.cpp
  decisions_http.cpp
  decide_http.cpp
  dexter_protocol.cpp
  dexter_server.cpp
  llamacpp_http.cpp
  openai_common.cpp
  openai_responses_request.cpp
  openai_responses_state.cpp
  openai_responses_response.cpp
  anthropic_messages_request.cpp
  anthropic_messages_response.cpp
  anthropic_messages_http.cpp
  openai_responses_store.cpp
  translate.cpp
  answer_now.cpp
  generation_service.cpp
  branch_memo.cpp
  request_events.cpp
  console_stats.cpp
  operational_log.cpp
  request_log.cpp
  http_server.cpp
  mcp_proxy.cpp
  load_report.cpp
  serve_metrics.cpp
  openai_responses_http.cpp
  serve_options.cpp
  stop_control.cpp
  model_registry.cpp
  conversation_homes.cpp
)
ninfer_internal_includes(ninfer_serve)
target_link_libraries(ninfer_serve PRIVATE kvmem)
target_link_libraries(ninfer_serve
  PUBLIC ninfer_engine ninfer_model_catalog Threads::Threads ninfer::json ninfer::httplib
  PRIVATE ninfer_media_acquire ninfer_product_logging ninfer_product_prompt_input
          ZLIB::ZLIB ${NINFER_SYSTEMONE_ZSTD_TARGET}
          ${NINFER_CUDART_TARGET})

# A WebUI is compiled in only from a local directory, never downloaded at configure time, so offline
# and hermetic builds are unaffected. scripts/fetch-webui.sh unpacks llama.cpp's released WebUI into
# such a directory. Its files compile in a library of their own that links nothing: Ninja runs a
# target's custom command after every library the target links is built, and starts the target's
# objects after the command. In ninfer_serve the generated source made each object of ninfer_serve
# and of the products above it wait for the whole library closure, so a build of a few objects
# (an object shard) compiled every library first.
add_library(ninfer_webui_assets STATIC)
ninfer_internal_includes(ninfer_webui_assets)
target_link_libraries(ninfer_serve PRIVATE ninfer_webui_assets)
set(NINFER_WEBUI_DIR "" CACHE PATH
    "Directory of built WebUI files (with index.html) to serve from ninfer-serve; empty embeds none")
if(NINFER_WEBUI_DIR)
  if(NOT EXISTS "${NINFER_WEBUI_DIR}/index.html" AND NOT EXISTS "${NINFER_WEBUI_DIR}/index.html.gz")
    message(FATAL_ERROR "NINFER_WEBUI_DIR has no index.html: ${NINFER_WEBUI_DIR}")
  endif()
  add_executable(ninfer_webui_embed webui/embed.cpp)
  file(GLOB_RECURSE NINFER_WEBUI_FILES CONFIGURE_DEPENDS "${NINFER_WEBUI_DIR}/*")
  set(NINFER_WEBUI_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/webui_assets.cpp")
  add_custom_command(
    OUTPUT "${NINFER_WEBUI_SOURCE}"
    COMMAND ninfer_webui_embed "${NINFER_WEBUI_SOURCE}" "${NINFER_WEBUI_DIR}"
    DEPENDS ninfer_webui_embed ${NINFER_WEBUI_FILES}
    COMMENT "Embedding the WebUI from ${NINFER_WEBUI_DIR}"
    VERBATIM)
  target_sources(ninfer_webui_assets PRIVATE "${NINFER_WEBUI_SOURCE}")
else()
  target_sources(ninfer_webui_assets PRIVATE webui_none.cpp)
endif()
