include(GoogleTest)

add_library(ignis_test_support STATIC
  support/test_env.cpp support/reference_ops.cpp support/tiny_fixtures.cpp
  support/qwen4_reference_ops.cpp)
target_include_directories(ignis_test_support PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ignis_test_support PUBLIC
  GTest::gtest ignis::core ignis::backend ignis::loader ignis::models ignis::synthetic
  ignis::nlohmann_json)
ignis_target_defaults(ignis_test_support)

# One label per executable (gtest_discover_tests mangles list-valued properties).
function(ignis_add_gtest name)
  cmake_parse_arguments(ARG "" "LABEL;TIMEOUT" "SOURCES;LIBS" ${ARGN})
  if(NOT ARG_TIMEOUT)
    set(ARG_TIMEOUT 600)
  endif()
  add_executable(${name} ${ARG_SOURCES})
  target_link_libraries(${name} PRIVATE ignis_test_support ${ARG_LIBS} GTest::gtest_main)
  ignis_target_defaults(${name})
  # PRE_TEST: discovery runs under ctest (so `setarch -R ctest` also covers it), not during ninja.
  gtest_discover_tests(${name}
    DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT 120
    PROPERTIES LABELS "${ARG_LABEL}" TIMEOUT ${ARG_TIMEOUT})
endfunction()

ignis_add_gtest(ignis_test_core LABEL unit SOURCES
  core/test_status_result.cpp core/test_dtype.cpp core/test_dtype_f8.cpp core/test_shape_tensor_view.cpp
  core/test_allocator_arena.cpp core/test_logging.cpp)
ignis_add_gtest(ignis_test_loader LABEL unit SOURCES
  loader/test_safetensors.cpp loader/test_weight_store.cpp loader/test_model_config.cpp
  loader/test_qwen4_config.cpp loader/test_block_fp8.cpp loader/test_qwen4_weights.cpp)
target_compile_definitions(ignis_test_loader PRIVATE
  IGNIS_QWEN4_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data/qwen4")
ignis_add_gtest(ignis_test_backend LABEL unit SOURCES
  backend/test_cpu_basic_ops.cpp backend/test_cpu_rope_kv.cpp backend/test_cpu_attention.cpp
  backend/test_cpu_sample.cpp backend/test_paged_kv_cache.cpp
  backend/test_thread_pool.cpp backend/test_cpu_gemm_block_fp8.cpp
  backend/test_qwen4_hc.cpp backend/test_qwen4_ple.cpp backend/test_qwen4_causal_conv.cpp
  backend/test_qwen4_gated_delta.cpp backend/test_qwen4_qsa.cpp backend/test_qwen4_moe.cpp)
target_include_directories(ignis_test_backend PRIVATE "${PROJECT_SOURCE_DIR}/src")
ignis_add_gtest(ignis_test_tokenizer LABEL unit LIBS ignis::tokenizer SOURCES
  tokenizer/test_pretokenizer.cpp tokenizer/test_tokenizer_synthetic.cpp tokenizer/test_pretokenizer_qwen4.cpp)
target_include_directories(ignis_test_tokenizer PRIVATE "${PROJECT_SOURCE_DIR}/src")
ignis_add_gtest(ignis_test_models LABEL unit SOURCES
  models/test_llama_family_tiny.cpp models/test_qwen4_ple_tables.cpp
  models/test_qwen4_state.cpp models/test_qwen4_tiny.cpp)
target_include_directories(ignis_test_models PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_compile_definitions(ignis_test_models PRIVATE
  IGNIS_QWEN4_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data/qwen4")
ignis_add_gtest(ignis_test_noalloc LABEL unit SOURCES models/test_forward_noalloc.cpp)
target_include_directories(ignis_test_noalloc PRIVATE "${PROJECT_SOURCE_DIR}/src")
ignis_add_gtest(ignis_test_qwen4_tiny_hf LABEL unit SOURCES golden/test_qwen4_tiny_hf_golden.cpp)
target_compile_definitions(ignis_test_qwen4_tiny_hf PRIVATE
  IGNIS_QWEN4_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data/qwen4")
ignis_add_gtest(ignis_test_qwen4_real LABEL golden TIMEOUT 7200
  SOURCES golden/test_qwen4_real_golden.cpp)
ignis_add_gtest(ignis_test_runtime LABEL unit LIBS ignis::runtime ignis::tokenizer SOURCES
  runtime/test_generator.cpp)
ignis_add_gtest(ignis_test_golden LABEL golden LIBS ignis::tokenizer ignis::runtime SOURCES
  golden/test_dtype_golden.cpp golden/test_tokenizer_golden.cpp golden/test_tiny_golden.cpp
  golden/test_qwen4_fp8_golden.cpp golden/test_qwen4_real_manifest.cpp)
ignis_add_gtest(ignis_test_golden_real LABEL slow TIMEOUT 1800
  LIBS ignis::tokenizer ignis::runtime SOURCES golden/test_real_model_golden.cpp)

if(IGNIS_BUILD_APPS)
  ignis_add_gtest(ignis_test_cli_args LABEL unit LIBS ignis::cli_args SOURCES apps/test_cli_args.cpp)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME smoke.cli_model_padding
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/apps/test_cli_padding.py"
              $<TARGET_FILE:ignis_cli>)
    set_tests_properties(smoke.cli_model_padding PROPERTIES LABELS smoke)
    add_test(NAME smoke.cli_inspect_qwen4
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/apps/test_cli_inspect_qwen4.py"
              $<TARGET_FILE:ignis_cli>)
    set_tests_properties(smoke.cli_inspect_qwen4 PROPERTIES LABELS smoke)
    add_test(NAME smoke.cli_synthetic_qwen4
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/apps/test_cli_qwen4_generate.py"
              $<TARGET_FILE:ignis_cli>)
    set_tests_properties(smoke.cli_synthetic_qwen4 PROPERTIES LABELS smoke)
    add_test(NAME smoke.cli_generate_qwen4_real
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/apps/test_cli_qwen4_generate.py"
              $<TARGET_FILE:ignis_cli> --real)
    set_tests_properties(smoke.cli_generate_qwen4_real PROPERTIES LABELS golden SKIP_RETURN_CODE 77 TIMEOUT 900)
  endif()
  foreach(_arch llama qwen2 qwen3)
    add_test(NAME smoke.cli_synthetic_${_arch}
      COMMAND ignis_cli --synthetic ${_arch} --prompt "hello world" --max-new-tokens 8)
    set_tests_properties(smoke.cli_synthetic_${_arch} PROPERTIES
      LABELS smoke PASS_REGULAR_EXPRESSION "finish=(eos|length)")
  endforeach()
endif()

if(IGNIS_ENABLE_CUDA)
  ignis_add_gtest(ignis_test_cuda LABEL cuda LIBS ignis::cuda_probe SOURCES cuda/test_cuda_probe.cpp)
endif()

add_test(NAME lint.forbidden_features
  COMMAND bash "${PROJECT_SOURCE_DIR}/scripts/check_forbidden_features.sh" "${PROJECT_SOURCE_DIR}")
set_tests_properties(lint.forbidden_features PROPERTIES LABELS lint)
