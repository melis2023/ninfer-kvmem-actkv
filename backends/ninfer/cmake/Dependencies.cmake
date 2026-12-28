find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# Windows links the static CUDA runtime so shipped binaries do not depend on a cudart DLL.
# NINFER_STATIC_CUDA_LIBS links the CUDA runtime and cuBLAS statically on every platform. A Linux
# build without PTX links copies of cuBLAS's archives that hold device code for its cards alone:
# cublas_cards.py leaves out the objects that only Hopper or data-center Blackwell cards use, and
# nvprune removes the PTX and those cards' code from the rest.
if(NINFER_STATIC_CUDA_LIBS AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT NINFER_CUDA_PTX)
  # A cuBLAS kernel without an image of a card's own architecture runs an older one of its major
  # version, so those stay too.
  set(_ninfer_cublas_code "")
  foreach(_ninfer_architecture IN ITEMS 60 61 70 75 80 86 89 120)
    string(REGEX REPLACE ".$" "" _ninfer_major ${_ninfer_architecture})
    foreach(_ninfer_listed IN LISTS NINFER_ARCHITECTURES)
      string(REGEX REPLACE "a$" "" _ninfer_listed ${_ninfer_listed})
      if(_ninfer_listed MATCHES "^${_ninfer_major}.$" AND
         _ninfer_architecture LESS_EQUAL _ninfer_listed AND
         NOT (_ninfer_architecture LESS_EQUAL 70 AND
              CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13))
        list(APPEND _ninfer_cublas_code
          --generate-code "arch=compute_${_ninfer_architecture},code=sm_${_ninfer_architecture}")
        break()
      endif()
    endforeach()
  endforeach()
  get_filename_component(_ninfer_cuda_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
  find_program(NINFER_NVPRUNE nvprune HINTS "${_ninfer_cuda_bin}" REQUIRED)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(_ninfer_cublas_dir "${CMAKE_BINARY_DIR}/third_party/cublas")
  string(REGEX REPLACE "a(;|$)" "\\1" _ninfer_cublas_cards "${NINFER_ARCHITECTURES}")
  list(JOIN _ninfer_cublas_cards "," _ninfer_cublas_cards)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_LIST_DIR}/cublas_cards.py"
            --cards "${_ninfer_cublas_cards}" --source "${_ninfer_cublas_dir}/absent_kernels.c"
            --output "${_ninfer_cublas_dir}/cards"
            "${CUDA_cublas_static_LIBRARY}" "${CUDA_cublasLt_static_LIBRARY}"
    COMMAND_ERROR_IS_FATAL ANY)
  set(_ninfer_cublas_archives "")
  foreach(_ninfer_library IN ITEMS cublas cublasLt)
    set(_ninfer_archive "${_ninfer_cublas_dir}/lib${_ninfer_library}_static.a")
    get_filename_component(_ninfer_input "${CUDA_${_ninfer_library}_static_LIBRARY}" NAME)
    execute_process(
      COMMAND "${NINFER_NVPRUNE}" ${_ninfer_cublas_code} -o "${_ninfer_archive}"
              "${_ninfer_cublas_dir}/cards/${_ninfer_input}"
      COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND "${CMAKE_RANLIB}" "${_ninfer_archive}" COMMAND_ERROR_IS_FATAL ANY)
    list(APPEND _ninfer_cublas_archives "${_ninfer_archive}")
  endforeach()
  file(REMOVE_RECURSE "${_ninfer_cublas_dir}/cards")
  add_library(ninfer_cublas_absent STATIC "${_ninfer_cublas_dir}/absent_kernels.c")
  set_target_properties(ninfer_cublas_absent PROPERTIES POSITION_INDEPENDENT_CODE ON)
  add_library(ninfer_cublas INTERFACE)
  target_link_libraries(ninfer_cublas INTERFACE
    ${_ninfer_cublas_archives} ninfer_cublas_absent CUDA::culibos CUDA::cudart_static)
  set(NINFER_CUDART_TARGET CUDA::cudart_static)
  set(NINFER_CUBLAS_TARGET ninfer_cublas)
elseif(NINFER_STATIC_CUDA_LIBS)
  set(NINFER_CUDART_TARGET CUDA::cudart_static)
  set(NINFER_CUBLAS_TARGET CUDA::cublas_static CUDA::cublasLt_static)
else()
  if(WIN32)
    set(NINFER_CUDART_TARGET CUDA::cudart_static)
  else()
    set(NINFER_CUDART_TARGET CUDA::cudart)
  endif()

  set(NINFER_CUBLAS_TARGET CUDA::cublas CUDA::cublasLt)
endif()

# The Windows build takes FFmpeg from vcpkg's CMake packages. Linux builds FFmpeg from its pinned
# release and links it statically (cmake/NinferFFmpeg.cmake). Both paths produce the same consumer
# target. With vcpkg's CMake toolchain its own FFmpeg find wrapper serves find_package.
# Without it a prebuilt triplet tree serves them:
# NINFER_VCPKG_TREE, which scripts\build-native.bat passes, or else the classic tree that the
# VCPKG_ROOT and VCPKG_TARGET_TRIPLET environment variables name. cmake/FindFFMPEG.cmake reads it
# and names it FFMPEG_VCPKG_TREE, for staging its DLLs beside the executables.
set(NINFER_VCPKG_TREE "" CACHE PATH
    "Prebuilt vcpkg triplet tree, <installed directory>/<triplet>, for a Windows build without the vcpkg toolchain")
if(WIN32 AND NOT VCPKG_TOOLCHAIN)
  set(_ninfer_vcpkg_tree "${NINFER_VCPKG_TREE}")
  if(NOT _ninfer_vcpkg_tree AND DEFINED ENV{VCPKG_ROOT} AND DEFINED ENV{VCPKG_TARGET_TRIPLET})
    set(_ninfer_vcpkg_tree "$ENV{VCPKG_ROOT}/installed/$ENV{VCPKG_TARGET_TRIPLET}")
  endif()
  if(NOT _ninfer_vcpkg_tree)
    message(FATAL_ERROR
      "A Windows build takes FFmpeg from vcpkg: configure with the vcpkg toolchain "
      "(CMAKE_TOOLCHAIN_FILE), or name a prebuilt triplet tree in NINFER_VCPKG_TREE "
      "(scripts\\build-native.bat passes one)")
  endif()
  file(TO_CMAKE_PATH "${_ninfer_vcpkg_tree}" _ninfer_vcpkg_tree)
  list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
  list(APPEND CMAKE_PREFIX_PATH "${_ninfer_vcpkg_tree}")
endif()
if(WIN32)
  find_package(FFMPEG REQUIRED)
  add_library(ninfer_ffmpeg_dependencies INTERFACE)
  target_include_directories(ninfer_ffmpeg_dependencies INTERFACE ${FFMPEG_INCLUDE_DIRS})
  target_link_directories(ninfer_ffmpeg_dependencies INTERFACE ${FFMPEG_LIBRARY_DIRS})
  target_link_libraries(ninfer_ffmpeg_dependencies INTERFACE ${FFMPEG_LIBRARIES})
  set(NINFER_FFMPEG_TARGET ninfer_ffmpeg_dependencies)
else()
  include(${CMAKE_CURRENT_LIST_DIR}/NinferFFmpeg.cmake)
endif()

# Repository-pinned header dependencies. No configure-time downloads.
add_library(ninfer::json INTERFACE IMPORTED GLOBAL)
target_include_directories(ninfer::json INTERFACE
  ${PROJECT_SOURCE_DIR}/third_party)

# Source base for the custom-template frontend; consumers will link it explicitly.
add_subdirectory(third_party/llama-jinja EXCLUDE_FROM_ALL)

# Tokenizer-aware grammar compiler and matcher behind structured (JSON) output.
add_subdirectory(third_party/xgrammar EXCLUDE_FROM_ALL)

# OrbitQuant's STQ library: RPBH rotation, activation quantization and the product of STQ tiles
# (src/ops/linear/stq/sources.cmake compiles it). The variable names another copy of the library.
set(NINFER_ORBITQUANT_STQ_DIR "${PROJECT_SOURCE_DIR}/third_party/orbitquant_stq" CACHE PATH
    "OrbitQuant's orbitquant_stq library")
if(NOT EXISTS "${NINFER_ORBITQUANT_STQ_DIR}/include/orbitquant/rpbh_cuda.h")
  message(FATAL_ERROR "NINFER_ORBITQUANT_STQ_DIR (${NINFER_ORBITQUANT_STQ_DIR}) holds no "
    "orbitquant_stq library with the RPBH rotation (include/orbitquant/rpbh_cuda.h)")
endif()

if(NINFER_BUILD_PRODUCT_SUPPORT)
  # cpp-httplib serves the HTTP API and fetches media URLs; Mbed TLS (cmake/NinferMbedTLS.cmake) is
  # its TLS backend. Every target that includes the header sees the same backend, so its classes
  # have one layout in the whole program.
  include(${CMAKE_CURRENT_LIST_DIR}/NinferMbedTLS.cmake)
  add_library(ninfer::httplib INTERFACE IMPORTED GLOBAL)
  target_include_directories(ninfer::httplib INTERFACE
    ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
  target_compile_definitions(ninfer::httplib INTERFACE CPPHTTPLIB_MBEDTLS_SUPPORT)
  target_link_libraries(ninfer::httplib INTERFACE ${NINFER_MBEDTLS_TARGET})
  find_package(ZLIB REQUIRED)
  find_package(zstd 1.4 CONFIG REQUIRED)
  if(TARGET zstd::libzstd_static)
    set(NINFER_SYSTEMONE_ZSTD_TARGET zstd::libzstd_static)
  else()
    set(NINFER_SYSTEMONE_ZSTD_TARGET zstd::libzstd_shared)
  endif()
  add_subdirectory(third_party/spdlog)
endif()
