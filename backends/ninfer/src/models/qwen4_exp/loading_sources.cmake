target_sources(ninfer_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/model.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dmtp_model.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/ngram_component.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/ngram_hash.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/ngram_profile.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/ngram_table.cpp"
)
target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/executor.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dflash2.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dmtp.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/draft_mentions.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/ngram_draft_prefetch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/expert_cache.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/expert_files.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/hybrid_experts.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/expert_stream.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/expert_misses.cu"
)
