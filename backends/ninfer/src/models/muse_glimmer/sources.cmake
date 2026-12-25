target_sources(ninfer_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/model.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/lora.cpp"
)
target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/draft_vocab.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/executor.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/memory_tier.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/kernels.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kv_format.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/rank_team.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision_kernels.cu"
)
