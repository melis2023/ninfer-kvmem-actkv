target_sources(ninfer_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/model.cpp"
)
target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/executor.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frame.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/history.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/jpeg.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/kernels.cu"
  "${CMAKE_CURRENT_LIST_DIR}/layout.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/library_products.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/pixels.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/readout.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/view.cpp"
)
# Their FP32 arithmetic repeats the release's operation by operation: GCC and Clang would fuse its
# products and sums where the host has FMA. The directory property reaches the target that compiles
# them; MSVC's default model already keeps them apart.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  foreach(source executor frame layout pixels readout)
    set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/${source}.cpp"
      APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
  endforeach()
endif()
