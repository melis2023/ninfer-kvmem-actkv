target_sources(ninfer_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/model.cpp"
)
target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/drafter.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dspine2.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dspine2_gdn.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dspine2_kernels.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dspine2_qsa.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dspine2_qsp.cu"
  "${CMAKE_CURRENT_LIST_DIR}/runtime.cpp"
)
