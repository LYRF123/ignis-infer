cmake_minimum_required(VERSION 3.25)
project(ignis_infer
  VERSION 0.0.1
  DESCRIPTION "Ignis LLM inference engine"
  HOMEPAGE_URL "https://github.com/LYRF123/ignis-infer"
  LANGUAGES C CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR "In-source builds are not allowed. Use: cmake --preset <name>")
endif()

option(IGNIS_ENABLE_CUDA "Enable CUDA targets (M0: toolchain probe only)" OFF)
option(IGNIS_ENABLE_SANITIZERS "Enable ASan and UBSan by default" OFF)
option(IGNIS_ENABLE_ASAN "Build with AddressSanitizer" ${IGNIS_ENABLE_SANITIZERS})
option(IGNIS_ENABLE_UBSAN "Build with UndefinedBehaviorSanitizer" ${IGNIS_ENABLE_SANITIZERS})
option(IGNIS_STATIC_SANITIZER_RUNTIME "Link libasan/libubsan statically (fallback)" OFF)
option(IGNIS_WERROR "Treat warnings as errors on ignis targets" ON)
option(IGNIS_BUILD_TESTS "Build tests" ON)
option(IGNIS_BUILD_APPS "Build apps" ON)
set(IGNIS_DEPS_CACHE "" CACHE PATH "Directory with pre-downloaded dependency archives (optional)")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 11.2)
  message(FATAL_ERROR "GCC >= 11.2 required (H100: devtoolset-11 11.2.1); got ${CMAKE_CXX_COMPILER_VERSION}")
endif()

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
# glibc < 2.34: without libpthread, libstdc++ treats std::mutex as a no-op (__gthread_active_p).
find_package(Threads REQUIRED)
include(IgnisCompile)
include(IgnisCuda)
include(Deps)

function(ignis_add_library name)
  cmake_parse_arguments(ARG "" "" "SOURCES;PUBLIC_DEPS;PRIVATE_DEPS" ${ARGN})
  add_library(${name} STATIC ${ARG_SOURCES})
  string(REGEX REPLACE "^ignis_" "" _short "${name}")
  add_library(ignis::${_short} ALIAS ${name})
  target_include_directories(${name}
    PUBLIC "${PROJECT_SOURCE_DIR}/include"
    PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(${name} PUBLIC ${ARG_PUBLIC_DEPS} PRIVATE ${ARG_PRIVATE_DEPS})
  ignis_target_defaults(${name})
endfunction()

ignis_add_library(ignis_core
  SOURCES src/core/status.cpp src/core/dtype.cpp src/core/device.cpp src/core/shape.cpp
          src/core/tensor_view.cpp src/core/allocator.cpp src/core/buffer.cpp
          src/core/arena.cpp src/core/logging.cpp
  PUBLIC_DEPS Threads::Threads)
if(IGNIS_ENABLE_CUDA)
  target_compile_definitions(ignis_core PUBLIC IGNIS_ENABLE_CUDA=1)
  target_link_libraries(ignis_core PUBLIC CUDA::nvtx3)
endif()

ignis_add_library(ignis_backend
  SOURCES src/backend/backend.cpp src/backend/sampling.cpp src/backend/paged_kv_cache.cpp
          src/backend/cpu_ref/cpu_ref_backend.cpp src/backend/cpu_ref/validate.cpp
          src/backend/cpu_ref/embedding.cpp src/backend/cpu_ref/rmsnorm.cpp
          src/backend/cpu_ref/rope_kv.cpp src/backend/cpu_ref/attention.cpp
          src/backend/cpu_ref/gemm.cpp src/backend/cpu_ref/activation.cpp
          src/backend/cpu_ref/sample.cpp src/backend/cpu_ref/thread_pool.cpp
          src/backend/cpu_ref/gemm_block_fp8.cpp src/backend/cpu_ref/qwen4/qwen4_ops_cpu.cpp
          src/backend/cpu_ref/qwen4/hyper_connection.cpp src/backend/cpu_ref/qwen4/ple.cpp
          src/backend/cpu_ref/qwen4/causal_conv.cpp src/backend/cpu_ref/qwen4/gated_delta.cpp
          src/backend/cpu_ref/qwen4/qsa.cpp src/backend/cpu_ref/qwen4/moe.cpp
  PUBLIC_DEPS ignis_core)

ignis_add_library(ignis_loader
  SOURCES src/models/loader/mapped_file.cpp src/models/loader/safetensors.cpp
          src/models/loader/safetensors_writer.cpp src/models/loader/weight_store.cpp
          src/models/loader/model_config.cpp src/models/quant/block_fp8.cpp
          src/models/qwen4/qwen4_config.cpp src/models/qwen4/ple_tables.cpp
          src/models/qwen4/qwen4_weights.cpp
  PUBLIC_DEPS ignis_core
  PRIVATE_DEPS ignis::nlohmann_json)

ignis_add_library(ignis_tokenizer
  SOURCES src/models/tokenizer/tokenizer.cpp src/models/tokenizer/tokenizer_json.cpp
          src/models/tokenizer/unicode.cpp src/models/tokenizer/pretokenizer.cpp
          src/models/tokenizer/byte_level.cpp src/models/tokenizer/added_vocab.cpp
          src/models/tokenizer/bpe.cpp src/models/tokenizer/stream_decoder.cpp
  PUBLIC_DEPS ignis_core
  PRIVATE_DEPS ignis::nlohmann_json ignis::utf8proc)

ignis_add_library(ignis_models
  SOURCES src/models/llama_family/rope.cpp src/models/llama_family/llama_weights.cpp
          src/models/llama_family/forward_plan.cpp src/models/llama_family/llama_family.cpp
          src/models/qwen4/forward_plan.cpp src/models/qwen4/qwen4_state.cpp
          src/models/qwen4/qwen4_model.cpp src/models/model_factory.cpp
  PUBLIC_DEPS ignis_core ignis_backend ignis_loader
  PRIVATE_DEPS ignis::nlohmann_json)

ignis_add_library(ignis_runtime
  SOURCES src/runtime/generator.cpp
  PUBLIC_DEPS ignis_models)

ignis_add_library(ignis_synthetic
  SOURCES src/models/synthetic/tiny_model.cpp src/models/synthetic/tiny_qwen4.cpp
  PUBLIC_DEPS ignis_core ignis_loader
  PRIVATE_DEPS ignis::nlohmann_json)

if(IGNIS_ENABLE_CUDA)
  ignis_add_library(ignis_cuda_probe
    SOURCES src/backend/cuda/cuda_probe.cu
    PUBLIC_DEPS ignis_core CUDA::cudart_static
    PRIVATE_DEPS ignis::cuda_options)
endif()

if(IGNIS_BUILD_APPS)
  add_subdirectory(apps)
endif()

if(IGNIS_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
