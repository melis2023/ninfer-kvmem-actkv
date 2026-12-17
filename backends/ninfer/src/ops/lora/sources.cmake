target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/litetree.cu"
  "${CMAKE_CURRENT_LIST_DIR}/lora.cu"
  "${CMAKE_CURRENT_LIST_DIR}/lora_carry.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/lora_file.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/lora_plan.cpp"
)
