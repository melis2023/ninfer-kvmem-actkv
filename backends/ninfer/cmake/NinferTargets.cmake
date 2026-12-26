# Internal headers are private to each compile owner. External headers come from
# the dependency targets (or a component-local include for bundled C sources).
function(ninfer_internal_includes target)
  target_include_directories(${target} PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src)
endfunction()

# ninfer_text_literals(variable file): the file's text as the elements of a C++ string_view array,
# for a source that configure_file() writes and that joins them once. MSVC rejects a string literal
# over 16,380 bytes (C2026) and adjacent literals that join to over 65,535 (C1091), so each element
# is a raw literal of at most 8 KiB that ends on a line boundary. Each is an `sv` literal, whose
# length the compiler already knows: with libstdc++, Clang measures a plain literal's characters
# one step at a time and exceeds its constexpr step budget over a long array.
function(ninfer_text_literals variable file)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}")
  file(READ "${file}" rest)
  set(literals "")
  string(LENGTH "${rest}" length)
  while(length GREATER 0)
    set(cut ${length})
    if(length GREATER 8192)
      string(SUBSTRING "${rest}" 0 8192 head)
      string(FIND "${head}" "\n" cut REVERSE)
      if(cut LESS 0)
        message(FATAL_ERROR "${file} has a line longer than 8 KiB")
      endif()
      math(EXPR cut "${cut} + 1")
    endif()
    string(SUBSTRING "${rest}" 0 ${cut} part)
    string(SUBSTRING "${rest}" ${cut} -1 rest)
    string(APPEND literals "            R\"ninfer_text(${part})ninfer_text\"sv,\n")
    string(LENGTH "${rest}" length)
  endwhile()
  set(${variable} "${literals}" PARENT_SCOPE)
endfunction()

# Every translation unit under src/ compiles in exactly one target, whose component declares the
# unit's compile settings and link requirements once; any other target links that target's
# library. A second target that compiled a copy would have to repeat those requirements by hand,
# and would build the unit differently or fail to link as soon as the owner changed them (a new
# driver API call in src/core/device.cu, say). Called once, after every target exists.
function(ninfer_check_source_owners)
  set(src_root "${PROJECT_SOURCE_DIR}/src/")
  set(pending "${PROJECT_SOURCE_DIR}")
  set(units "")
  while(pending)
    list(POP_FRONT pending dir)
    get_property(subdirs DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
    list(APPEND pending ${subdirs})
    get_property(targets DIRECTORY "${dir}" PROPERTY BUILDSYSTEM_TARGETS)
    foreach(target IN LISTS targets)
      get_target_property(target_dir ${target} SOURCE_DIR)
      get_target_property(sources ${target} SOURCES)
      if(NOT sources)
        continue()
      endif()
      foreach(source IN LISTS sources)
        if(source MATCHES "\\$<" OR NOT source MATCHES "\\.(c|cc|cpp|cxx|cu)$")
          continue()
        endif()
        cmake_path(ABSOLUTE_PATH source BASE_DIRECTORY "${target_dir}" NORMALIZE
          OUTPUT_VARIABLE path)
        string(FIND "${path}" "${src_root}" at)
        if(NOT at EQUAL 0)
          continue()
        endif()
        string(MD5 key "${path}")
        if(NOT DEFINED owners_${key})
          list(APPEND units "${key}")
          set(path_${key} "${path}")
        endif()
        list(APPEND owners_${key} ${target})
      endforeach()
    endforeach()
  endwhile()
  set(violations "")
  foreach(key IN LISTS units)
    list(REMOVE_DUPLICATES owners_${key})
    list(LENGTH owners_${key} count)
    if(count GREATER 1)
      file(RELATIVE_PATH shown "${PROJECT_SOURCE_DIR}" "${path_${key}}")
      list(JOIN owners_${key} ", " shown_owners)
      list(APPEND violations "  ${shown}: ${shown_owners}")
    endif()
  endforeach()
  if(violations)
    list(JOIN violations "\n" violations)
    message(FATAL_ERROR "A translation unit under src/ compiles in exactly one target; link that "
      "target's library instead of compiling the unit again:\n${violations}")
  endif()
endfunction()

# Device code is compressed in every fatbin: the INT8-family small-T attention alone instantiates
# over a hundred kernels per query width (route tiers x KV codings x inputs), and uncompressed the
# ops archive passed the 2 GiB that a linked image can address with 32-bit relocations. Compressed
# for size it is about 3.5x smaller; the driver expands a module when it loads.
set(NINFER_CUDA_FATBIN_OPTIONS "-Xfatbin=-compress-all")
# The default (speed) mode barely shrinks these kernels; the size mode, from CUDA 12.8, does.
if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
  list(APPEND NINFER_CUDA_FATBIN_OPTIONS "-compress-mode=size")
endif()

# ninfer_cuda_fp8_units(target pattern): the target's CUDA units that match the pattern convert FP8
# values in device code. A build whose sm_86 code serves sm_89 cards (CMakeLists.txt) compiles an
# sm_89 image for them as well: a conversion is one instruction there and a software routine on
# sm_86, which makes an FP8 kernel up to eight times as long. Called from the directory that adds
# the target, for units that compile for the build's architectures.
function(ninfer_cuda_fp8_units target pattern)
  if(NOT NINFER_SM86_SERVES_SM89)
    return()
  endif()
  get_target_property(units ${target} SOURCES)
  list(FILTER units INCLUDE REGEX "${pattern}")
  if(NOT units)
    message(FATAL_ERROR "No source of ${target} matches ${pattern}")
  endif()
  set_property(SOURCE ${units} APPEND PROPERTY COMPILE_OPTIONS
    "--generate-code=arch=compute_89,code=[sm_89]")
  set_property(SOURCE ${units} APPEND PROPERTY COMPILE_DEFINITIONS NINFER_SM89_IMAGE=1)
endfunction()

# Whole-program device code: every device symbol is defined and used in one translation unit (no
# extern __device__ or __constant__, no cross-unit device calls), and relocatable device code made
# ptxas assume external linkage, lower computed-lane shuffles to out-of-line calls and give up
# pipelining loads across loop back edges.
function(ninfer_cuda_archive target)
  if(WIN32)
    set_target_properties(${target} PROPERTIES CUDA_RUNTIME_LIBRARY Static)
  endif()
  target_compile_options(${target} PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:${NINFER_CUDA_FATBIN_OPTIONS}>")
  if(NINFER_SM86_SERVES_SM89)
    target_compile_definitions(${target} PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:NINFER_SM86_SERVES_SM89=1>)
  endif()
endfunction()

function(ninfer_cuda_non_rdc_archive target)
  set_target_properties(${target} PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
  ninfer_cuda_archive(${target})
endfunction()

# Links a static archive whole into a Windows DLL and exports the `expected` explicit
# instantiations of the function template `symbol` it defines, and nothing else of it. Automatic
# exports (WINDOWS_EXPORT_ALL_SYMBOLS) read only the DLL's own objects; CMake merges this
# module-definition file into them. The archive's sources stay as every other build compiles them.
# The archive's own link step writes the file. As the output of a custom command of the DLL, it
# would make Ninja compile the archive before any object of a target that links the DLL.
function(ninfer_export_archive_instantiations dll archive symbol expected)
  get_filename_component(_ninfer_linker_dir "${CMAKE_LINKER}" DIRECTORY)
  find_program(NINFER_DUMPBIN dumpbin HINTS "${_ninfer_linker_dir}" REQUIRED)
  set(_ninfer_definitions "${CMAKE_CURRENT_BINARY_DIR}/${archive}_exports.def")
  add_custom_command(TARGET ${archive} POST_BUILD
    COMMAND ${CMAKE_COMMAND}
      "-DDUMPBIN=${NINFER_DUMPBIN}"
      "-DARCHIVE=$<TARGET_FILE:${archive}>"
      "-DSYMBOL=${symbol}"
      "-DEXPECTED=${expected}"
      "-DOUTPUT=${_ninfer_definitions}"
      -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/ArchiveExports.cmake"
    BYPRODUCTS "${_ninfer_definitions}"
    VERBATIM)
  target_sources(${dll} PRIVATE "${_ninfer_definitions}")
  target_link_libraries(${dll} PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,${archive}>")
endfunction()

# Runtime DLL staging for the apps and tests.
#
# ninfer / ninfer-serve (and fully-linked test binaries) statically import the
# FFmpeg runtime DLLs (avutil/avcodec/avformat/swscale/swresample plus their own
# deps, e.g. z.dll). The vcpkg IMPORTED_LINK_DEPENDENT_LIBRARIES hook
# does not reliably stage them into the output tree, and the Windows loader will not
# search the vcpkg bin dir when the exe is launched directly -- it only searches the
# exe's own directory, system dirs, and PATH. An unresolved import aborts the process
# before main (0xC0000135). Stage the full closure next to each binary so it runs
# standalone.

# Collect the FFmpeg runtime DLLs from the vcpkg bin tree into <out_var>.
function(ninfer_runtime_dll_list out_var)
  set(_list "")
  if(WIN32 AND NINFER_WINDOWS_KERNEL_DLL AND TARGET ninfer_kernels)
    list(APPEND _list "$<TARGET_FILE:ninfer_kernels>")
  endif()
  if(WIN32 AND NINFER_SYSTEMONE_ZSTD_TARGET STREQUAL "zstd::libzstd_shared")
    list(APPEND _list "$<TARGET_FILE:zstd::libzstd_shared>")
  endif()
  if(WIN32 AND DEFINED FFMPEG_VCPKG_TREE)
    foreach(_ninfer_dll_glob
      "avutil-*.dll" "avcodec-*.dll" "avformat-*.dll" "swscale-*.dll"
      "swresample-*.dll" "z.dll" "libz.dll" "zlib1.dll" "zlib.dll")
      file(GLOB _ninfer_dlls "${FFMPEG_VCPKG_TREE}/bin/${_ninfer_dll_glob}")
      list(APPEND _list ${_ninfer_dlls})
    endforeach()
    list(REMOVE_DUPLICATES _list)
  endif()
  set(${out_var} "${_list}" PARENT_SCOPE)
endfunction()

function(ninfer_stage_runtime_dlls target)
  ninfer_runtime_dll_list(_ninfer_rt_dlls)
  if(NOT _ninfer_rt_dlls)
    if(WIN32 AND DEFINED FFMPEG_VCPKG_TREE)
      message(WARNING
        "ninfer: no runtime DLLs found under ${FFMPEG_VCPKG_TREE}/bin; "
        "skipping staging for ${target}")
    endif()
    return()
  endif()
  add_custom_command(TARGET ${target} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      ${_ninfer_rt_dlls} $<TARGET_FILE_DIR:${target}>
    COMMENT "Staging runtime DLLs (FFmpeg) next to ${target}")
endfunction()

# Stage the shared FFmpeg closure once next to the test executables. All test
# exes share a single per-config runtime directory, so one copy serves every one of
# them (anchored on any always-built test target for the directory).
function(ninfer_stage_test_runtime_dlls anchor_target)
  if(NOT WIN32)
    return()
  endif()
  ninfer_runtime_dll_list(_ninfer_test_rt_dlls)
  if(NOT _ninfer_test_rt_dlls)
    return()
  endif()
  add_custom_target(ninfer_stage_test_runtime_dlls ALL
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${_ninfer_test_rt_dlls}
            "$<TARGET_FILE_DIR:${anchor_target}>"
    DEPENDS ${anchor_target}
    COMMENT "Staging runtime DLLs (FFmpeg) next to test executables")
endfunction()
