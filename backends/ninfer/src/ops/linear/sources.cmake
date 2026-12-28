target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/linear.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/q4/fractional.cu"
  "${CMAKE_CURRENT_LIST_DIR}/q4/fractional_int8.cu"
  "${CMAKE_CURRENT_LIST_DIR}/part_projection.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/common/route_table.cpp"
)

include("${CMAKE_CURRENT_LIST_DIR}/bf16/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/fp8/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/nvfp4/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/q4/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/q5/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/q6/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/q8/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/sm60/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/sm70/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/t2/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/gguf/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/stq/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/t5/sources.cmake")
