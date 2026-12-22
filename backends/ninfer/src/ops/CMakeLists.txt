# Compile policy is owned here; each semantic family explicitly contributes sources.
add_library(ninfer_ops STATIC)
ninfer_internal_includes(ninfer_ops)
ninfer_cuda_archive(ninfer_ops)
target_link_libraries(ninfer_ops PUBLIC ninfer_core)
# The opt-in cuBLAS prefill route hands its GEMM to cuBLAS; see
# ops/linear_swiglu/q4cublas/w4_cublas_prefill.h for why that route exists.
target_link_libraries(ninfer_ops PRIVATE ${NINFER_CUBLAS_TARGET})

# Warp-specialized SM120 NVFP4 kernels use setmaxnreg to transfer registers from
# producer to consumer warpgroups. RDC makes ptxas discard that contract. These
# self-contained kernels therefore use a non-RDC archive and host launchers.
# The SM120 tensor-core qualifiers do not exist on sm_86/sm_89, so this fork creates the archive
# only in a build with 120a, and compiles it for 120a alone; only a card that runs the 120a code
# launches its kernels. Family manifests add to it only when the target exists.
if(NINFER_ARCH_BLACKWELL)
  add_library(ninfer_nvfp4_non_rdc STATIC)
  set_target_properties(ninfer_nvfp4_non_rdc PROPERTIES CUDA_ARCHITECTURES 120a-real)
  ninfer_internal_includes(ninfer_nvfp4_non_rdc)
  ninfer_cuda_non_rdc_archive(ninfer_nvfp4_non_rdc)
  target_link_libraries(ninfer_nvfp4_non_rdc PRIVATE
    ninfer_core ${NINFER_CUDART_TARGET} CUDA::cuda_driver)
  target_link_libraries(ninfer_ops PRIVATE ninfer_nvfp4_non_rdc)
endif()

include(basic_sources.cmake)
include("${CMAKE_CURRENT_LIST_DIR}/attn_input_proj/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/candidate_selector/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/context_kv_materialize/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/dspine/sources.cmake")
target_sources(ninfer_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/dmtp.cu")
include("${CMAKE_CURRENT_LIST_DIR}/dynamic_grouped_conv/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/gdn_gating_proj/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/gdn_input_proj/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/kv_cache/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_add/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_attention/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_pair/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_swiglu/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_topk/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/lora/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/rmsnorm_rope/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/softmax_attention/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/token_sums/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/sparse_moe/sources.cmake")

set(_ninfer_fp8_archs "")
if(NINFER_ARCH_ADA)
  list(APPEND _ninfer_fp8_archs 89-real)
endif()
if(NINFER_ARCH_BLACKWELL)
  list(APPEND _ninfer_fp8_archs 120a-real)
endif()
set(_ninfer_fp8_pattern "/fp8/[^/]+(_a8(_unified)?|_fused_norm_quantize)\\.cu$")
if(NINFER_COMPAT_PATH)
  if(NOT NINFER_ARCH_BLACKWELL)
    get_target_property(ninfer_ops_sources ninfer_ops SOURCES)
    list(FILTER ninfer_ops_sources EXCLUDE REGEX "nvfp4/.+_(w4a4|a4)\\.cu$")
    if(NOT _ninfer_fp8_archs)
      list(FILTER ninfer_ops_sources EXCLUDE REGEX "${_ninfer_fp8_pattern}")
      list(APPEND ninfer_ops_sources "${CMAKE_CURRENT_LIST_DIR}/fp8_sm86_stubs.cpp")
    endif()
    list(APPEND ninfer_ops_sources "${CMAKE_CURRENT_LIST_DIR}/nvfp4_sm86_stubs.cpp")
    set_property(TARGET ninfer_ops PROPERTY SOURCES ${ninfer_ops_sources})
  endif()
  target_compile_definitions(ninfer_ops PUBLIC NINFER_SM8X_COMPAT=1)
endif()
if(NINFER_ARCH_BLACKWELL)
  target_compile_definitions(ninfer_ops PUBLIC NINFER_SM120_NVFP4=1 NINFER_SM120_FP8=1)
endif()
if(NINFER_ARCH_ADA)
  target_compile_definitions(ninfer_ops PUBLIC NINFER_SM89_FP8=1)
endif()

# Compile each specialized kernel only for devices that can launch it. Legacy FP8 A8
# supports Ada and Blackwell. TMA and NVFP4 require Blackwell. Keep these units in the
# archive without PTX, and retain the tier definitions of the whole build.
# CUDA 13 gives every translation unit its own host stub of a template kernel
# (-static-global-template-stub), so each unit launches its own module's copy. CUDA 12 merges the
# stubs of identical instantiations, and the runtime may then look a kernel up in the module of the
# unit with fewer architectures: under CUDA 12 (the Volta family), a kernel template such a unit
# instantiates must not be launched on another tier's card from any other unit.
function(ninfer_ops_route_family name architectures pattern)
  get_target_property(sources ninfer_ops SOURCES)
  set(family ${sources})
  list(FILTER family INCLUDE REGEX "${pattern}")
  if(NOT family)
    message(FATAL_ERROR "No ninfer_ops source belongs to the ${name} route family (${pattern})")
  endif()
  list(FILTER sources EXCLUDE REGEX "${pattern}")
  set_property(TARGET ninfer_ops PROPERTY SOURCES ${sources})
  add_library(ninfer_ops_${name} OBJECT ${family})
  set_target_properties(ninfer_ops_${name} PROPERTIES CUDA_ARCHITECTURES "${architectures}")
  ninfer_internal_includes(ninfer_ops_${name})
  ninfer_cuda_archive(ninfer_ops_${name})
  target_link_libraries(ninfer_ops_${name} PRIVATE ninfer_core)
  target_sources(ninfer_ops PRIVATE $<TARGET_OBJECTS:ninfer_ops_${name}>)
endfunction()

list(LENGTH NINFER_ARCHITECTURES _ninfer_ops_architecture_count)
if(_ninfer_ops_architecture_count GREATER 1)
  if(_ninfer_fp8_archs)
    ninfer_ops_route_family(fp8_a8 "${_ninfer_fp8_archs}" "${_ninfer_fp8_pattern}")
  endif()
  if(NINFER_ARCH_BLACKWELL)
    ninfer_ops_route_family(nvfp4_a4 120a-real
      "/nvfp4/[^/]+_(w4a4|a4)\\.cu$|/causal_cache/nvfp4/prompt_fast\\.cu$")
  endif()
  list(GET NINFER_ARCHITECTURES 0 _ninfer_ops_first_architecture)
  set(_ninfer_pascal_archs "")
  if("60" IN_LIST NINFER_ARCHITECTURES)
    list(APPEND _ninfer_pascal_archs 60-real)
  endif()
  if("61" IN_LIST NINFER_ARCHITECTURES)
    list(APPEND _ninfer_pascal_archs 61-real)
  endif()
  # The FP16 projections serve the cards without BF16 tensor cores: Pascal, Volta and Turing.
  # The small-T kernels need tensor cores.
  set(_ninfer_fp16_core_archs "")
  if(NINFER_ARCH_VOLTA)
    list(APPEND _ninfer_fp16_core_archs 70-real)
  endif()
  if(NINFER_ARCH_TURING)
    list(APPEND _ninfer_fp16_core_archs 75-real)
  endif()
  set(_ninfer_fp16_archs ${_ninfer_pascal_archs} ${_ninfer_fp16_core_archs})
  foreach(archs _ninfer_fp16_core_archs _ninfer_fp16_archs)
    if(NOT ${archs})
      set(${archs} "${_ninfer_ops_first_architecture}-real")
    endif()
  endforeach()
  ninfer_ops_route_family(fp16_projection "${_ninfer_fp16_archs}"
    "/linear/sm70/sm70_(gemm|dequantize|project|integer)\\.cu$")
  ninfer_ops_route_family(fp16_small "${_ninfer_fp16_core_archs}" "/linear/sm70/sm70_small\\.cu$")
  if(_ninfer_pascal_archs)
    ninfer_ops_route_family(sm60 "${_ninfer_pascal_archs}"
      "/linear/sm60/[^/]+\\.cu$|/causal_cache/sm60/prompt\\.cu$")
  else()
    ninfer_ops_route_family(sm60 "${_ninfer_ops_first_architecture}-real"
      "/linear/sm60/[^/]+\\.cu$|/causal_cache/sm60/prompt\\.cu$")
  endif()
endif()

# The pure and fused Linear routers select only legacy schedules on Pascal and Turing,
# including forced schedules. Keep shared general launches and NVFP4 (the INT8 policy
# also calls unified implementations from legacy routes) in the full architecture set.
# CUDA 12.9 can give the narrower units private template stubs, as CUDA 13 does by
# default. Without them the linker can redirect a legacy launch to a narrower module.
if(NOT NINFER_CUDA_PTX AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9
    AND (NINFER_ARCH_PASCAL OR NINFER_ARCH_TURING)
    AND (NINFER_ARCH_VOLTA OR NINFER_ARCH_AMPERE OR NINFER_ARCH_BLACKWELL))
  set(_ninfer_unified_archs ${CMAKE_CUDA_ARCHITECTURES})
  list(FILTER _ninfer_unified_archs EXCLUDE REGEX "^(60|61|75)-real$")
  ninfer_ops_route_family(unified_linear "${_ninfer_unified_archs}"
    "/linear/q8/shapes/unified/[^/]+[.]cu$|/(q4|q5|q8|q4_q5|bf16)/[^/]+_unified[.]cu$|/linear/bf16/shapes/[^/]+_unified[.]cu$|/linear_topk/q[48](_m64)?_unified[.]cu$")
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13)
    target_compile_options(ninfer_ops_unified_linear PRIVATE --static-global-template-stub=true)
  endif()
endif()

# The units that convert FP8 values: FP8 weights, the FP8 scales of NVFP4 rows and experts, the KV
# formats with FP8 or NVFP4 planes and the indexer's E4M3 pooled keys. The families above are no
# longer among these sources.
ninfer_cuda_fp8_units(ninfer_ops "/fp8/.+\\.cu$|/linear_topk/fp8[^/]*\\.cu$|/token_sums/attention_page_mass\\.cu$")
ninfer_cuda_fp8_units(ninfer_ops
  "/causal_cache/(nvfp4|k8v4|sm70)/prompt\\.cu$|/causal_cache/small_t_(fp8|nvfp4|k8v4)_h[^/]+\\.cu$")
ninfer_cuda_fp8_units(ninfer_ops
  "/kv_cache/(row128_rotate|append/((k8v4|nvfp4)_)?launch)\\.cu$|/sparse_attention/sparse_attention\\.cu$")
ninfer_cuda_fp8_units(ninfer_ops
  "/moe_experts/(dense_rows|moe_experts_gguf|moe_experts_native|moe_latent_gguf)\\.cu$|/sparse_moe/(decode|prefill)/[^/]+_kernels\\.cu$")
ninfer_cuda_fp8_units(ninfer_ops
  "/(launcher/embed_gather|ple_inject/ngram_rows|qsa_indexer/qsa_indexer)\\.cu$")

# Windows release builds divide the device code between the shared runtime and this kernel DLL:
# the Windows loader refuses a PE image whose SizeOfImage passes 0x77000000 (1904 MiB). The DLL
# holds the GGML kernels and the INT8-family small-T attention units, with the device-tier probe
# and the installed route profiles that both they and the static Ops use. The GGML, tier and route
# objects compile independently of DLL-only definitions, preserving their cache identity, and are
# exported whole; their bridges import no global data or virtual tables. The small-T archive is
# linked whole and exports only its launch instantiations (launch_small_t_i8_tiled, _pipelined and
# _sm70, one per unit; the router in ninfer_ops calls them): each unit instantiates dozens of
# kernels, and a DLL can name at most 65535 exports. The DLL links its own copy of the device
# layer's launch helpers (core/device_launch.cpp), bound to its own CUDA runtime.
if(NINFER_WINDOWS_KERNEL_DLL)
  add_library(ninfer_kernels SHARED
    $<TARGET_OBJECTS:ninfer_ggml_quants> $<TARGET_OBJECTS:ninfer_device_tier>
    $<TARGET_OBJECTS:ninfer_device_route>)
  set_target_properties(ninfer_kernels PROPERTIES
    WINDOWS_EXPORT_ALL_SYMBOLS ON
    LINKER_LANGUAGE CUDA CUDA_RUNTIME_LIBRARY Static
    CUDA_SEPARABLE_COMPILATION OFF CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
  ninfer_export_archive_instantiations(ninfer_kernels ninfer_small_t_i8 "launch_small_t_i8_[a-z0-9]+"
    ${NINFER_SMALL_T_I8_INSTANTIATIONS})
  target_link_libraries(ninfer_kernels PRIVATE ninfer_core ${NINFER_CUDART_TARGET} ${NINFER_CUBLAS_TARGET})
  target_link_libraries(ninfer_ops PRIVATE ninfer_kernels)
endif()
