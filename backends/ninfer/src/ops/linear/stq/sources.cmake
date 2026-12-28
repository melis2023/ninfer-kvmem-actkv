# OrbitQuant's kernels, compiled from the library's own sources with this project's CUDA runtime,
# architectures and code generation options. One plain archive: its headers stay out of other units.
add_library(ninfer_orbitquant_stq STATIC
  "${NINFER_ORBITQUANT_STQ_DIR}/src/rpbh.cpp"
  "${NINFER_ORBITQUANT_STQ_DIR}/src/rpbh.cu"
  "${NINFER_ORBITQUANT_STQ_DIR}/src/stq.cpp"
  "${NINFER_ORBITQUANT_STQ_DIR}/src/stq_product.cu")
target_include_directories(ninfer_orbitquant_stq PUBLIC "${NINFER_ORBITQUANT_STQ_DIR}/include")
ninfer_cuda_non_rdc_archive(ninfer_orbitquant_stq)
target_link_libraries(ninfer_orbitquant_stq PRIVATE ${NINFER_CUDART_TARGET} Threads::Threads)
target_link_libraries(ninfer_ops PRIVATE ninfer_orbitquant_stq)

target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/stq_linear.cu"
  "${CMAKE_CURRENT_LIST_DIR}/orbit_linear.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/orbit_long_block.cu"
  "${CMAKE_CURRENT_LIST_DIR}/orbit_long_rows.cu"
  "${CMAKE_CURRENT_LIST_DIR}/orbit_rows.cu"
  "${CMAKE_CURRENT_LIST_DIR}/orbit_vector.cu"
)
