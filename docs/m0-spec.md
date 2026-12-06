# ignis-infer M0 实施规格（交给 GPT-6.2-Sol）

**说明**
- 下面的规格只是文本，我没有在虚拟机或 H100 上创建任何文件。
- 在本容器里我核实了两组事实：
  - 依赖版本和 SHA256。我下载了三个固定版本的压缩包并计算了哈希：GoogleTest 1.17.0（最低 CMake 3.16、要求 C++17）、nlohmann/json 3.12.0、utf8proc 2.10.0（Unicode 16，MIT 许可）。
  - 三个参考模型的 `tokenizer.json` 和 `config.json`：Qwen2.5-0.5B、Qwen3-0.6B、unsloth/Llama-3.2-1B。下文的正则、规范化器、`ignore_merges`、merges 格式、特殊 token 标志和 config 默认值都以这些文件为准。
  - 核实用的临时文件已删除。
- **H100 上还没核实的项目**交给 `scripts/h100_preflight.sh` 实测：
  - conda 里的 cmake 是否 ≥3.25；
  - devtoolset-11 的 libasan/libubsan 是否齐全；
  - 容器里 LeakSanitizer 能否运行；
  - `vm.mmap_rnd_bits` 的取值；
  - 主机能否访问 GitHub 和 HF；
  - py310 环境的路径，以及有没有装 transformers；
  - 服务器上有没有现成的 Qwen2.5-0.5B 副本。
- 文中的耗时、内存数字都是推算，不是实测。
- 有一处偏离原要求：分词器的 golden 用 JSONL 保存（文本更适合 JSON），数值类 golden 仍用 safetensors。

---

## 0. M0 范围与全局规则

**范围内：** core 层、CPU 参考后端（7 个算子 + 分页 KV 缓存）、safetensors/config 加载器、字节级 BPE 分词器、LlamaFamily（Llama-3 / Qwen2(.5) / Qwen3）、单序列生成器、CLI、golden 工具、CUDA 工具链探针（只检查工具链，没有推理 kernel）。

**M0 不做：** CUDA kernel、多线程、量化、对话模板、服务端、调度器、滑动窗口、YaRN/dynamic/linear RoPE、MoE、Python 绑定、部分旋转（partial rotary）、`mlp_bias`。遇到这些一律返回 `kUnimplemented`，不能悄悄算错。

**编码规则（GCC 11.2.1 + glibc 2.17）：**

| 规则 | 说明 |
|---|---|
| C++20，`CXX_EXTENSIONS OFF` | `std::span`、`<bit>`（`bit_cast`）、`<concepts>`、默认 `==`/`<=>`、指定初始化器、`[[likely]]`、`std::filesystem`、`<charconv>`（仅整数）都可以用 |
| **禁用头文件** | `<format>` `<expected>` `<print>` `<stacktrace>` `<generator>` `<mdspan>` `<flat_map>` `<ranges>` |
| **禁用 API** | `std::move_only_function`、`std::to_underlying`、`std::unreachable`、`std::byteswap`、`std::views::*`、浮点 `to_chars/from_chars`（数字解析交给 nlohmann）、`std::stable_sort`/`std::async`（在 `src/` 里禁用）、`std::cout`/`printf`（`src/` 里只有 `src/core/logging.cpp` 例外） |
| **glibc 2.17 没有的符号** | `gettid()`（改用 `syscall(SYS_gettid)`）、`memfd_create`、`getrandom`、`reallocarray`、`explicit_bzero`、`copy_file_range`、`statx` |
| 不抛异常的 API | `include/` 和 `src/` 里不出现 `throw`。nlohmann 的异常在解析函数边界用 `catch (const nlohmann::json::exception&)` 接住并转成 `Status`；`json::parse(..., nullptr, /*allow_exceptions=*/false)` + `is_discarded()` |
| 失败处理 | 用户或文件输入出错 → 返回 `Status`。`IGNIS_CHECK` 只用于程序员违反不变量，失败即 abort |
| 浮点 | 全局 `-ffp-contract=off`，禁止 `-ffast-math/-Ofast`。CPU 参考实现在相同输入下**逐位确定**（单线程，累加顺序固定） |
| 命名 | 命名空间 `ignis`；类型用 PascalCase，函数和变量用 snake_case，枚举值用 `kName`，成员变量带尾下划线 `x_`；只在 `.cpp` 里用的函数放进匿名命名空间（配合 `-Wmissing-declarations`） |
| 字节序 | 在 `dtype.cpp` 和 `safetensors.cpp` 里 `static_assert(std::endian::native == std::endian::little)` |
| 类型双关 | 只用 `std::bit_cast`/`std::memcpy`，不对 float 和 int 之间做 `reinterpret_cast` |
| 线程安全 | M0 中 Backend、Model、Generator、PagedKvCache **不保证**线程安全；`Tokenizer` 的 const 方法是线程安全的 |

**分层（不允许循环依赖）：**
- `core` ← `backend`（接口 + cpu_ref + paged_kv_cache）← `models`（llama_family）← `runtime`（generator）← `apps`
- `core` ← `loader` ← `models`；`core` ← `tokenizer`；`loader` ← `synthetic`

---

## 1. M0 文件树（完整）

```
ignis-infer/
├── .clang-format                 # BasedOnStyle: Google; ColumnLimit: 100; DerivePointerAlignment: false; PointerAlignment: Left
├── .gitignore                    # /build/ /.cache/ __pycache__/ *.pyc .DS_Store /compile_commands.json
├── CMakeLists.txt
├── CMakePresets.json
├── LICENSE                       # existing
├── README.md                     # existing; add "Build & test (M0)" section → link docs/m0/BUILD_H100.md
├── docs/m0/BUILD_H100.md         # copy of §8 commands
├── cmake/
│   ├── Deps.cmake
│   ├── IgnisCompile.cmake
│   └── IgnisCuda.cmake
├── include/ignis/
│   ├── core/
│   │   ├── macros.h  str_cat.h  status.h  result.h  dtype.h  device.h
│   │   ├── shape.h  tensor_view.h  allocator.h  buffer.h  arena.h  logging.h
│   ├── backend/
│   │   ├── attention_metadata.h  backend.h  sampling.h  paged_kv_cache.h
│   │   ├── cpu_ref_backend.h  cuda_probe.h
│   ├── models/
│   │   ├── model_config.h  safetensors.h  weight_store.h  rope.h
│   │   ├── causal_lm.h  llama_family.h  tokenizer.h  synthetic.h
│   └── runtime/generator.h
├── src/
│   ├── core/  status.cpp dtype.cpp device.cpp shape.cpp tensor_view.cpp allocator.cpp
│   │          buffer.cpp arena.cpp logging.cpp asan.h
│   ├── backend/  backend.cpp sampling.cpp paged_kv_cache.cpp
│   ├── backend/cpu_ref/  cpu_ref_backend.cpp validate.h validate.cpp kernels.h
│   │          embedding.cpp rmsnorm.cpp rope_kv.cpp attention.cpp gemm.cpp activation.cpp sample.cpp
│   ├── backend/cuda/cuda_probe.cu                       # only built with IGNIS_ENABLE_CUDA
│   ├── models/loader/  json_util.h mapped_file.h mapped_file.cpp safetensors.cpp
│   │          safetensors_writer.cpp weight_store.cpp model_config.cpp
│   ├── models/tokenizer/  tokenizer.cpp tokenizer_json.h tokenizer_json.cpp unicode.h unicode.cpp
│   │          pretokenizer.h pretokenizer.cpp byte_level.h byte_level.cpp added_vocab.h
│   │          added_vocab.cpp bpe.h bpe.cpp stream_decoder.cpp
│   ├── models/llama_family/  rope.cpp llama_weights.h llama_weights.cpp forward_plan.h
│   │          forward_plan.cpp llama_family.cpp
│   ├── models/synthetic/tiny_model.cpp
│   └── runtime/generator.cpp
├── apps/ignis_cli/  args.h args.cpp main.cpp
├── tests/
│   ├── CMakeLists.txt
│   ├── support/  test_env.h test_env.cpp reference_ops.h reference_ops.cpp tiny_fixtures.h tiny_fixtures.cpp
│   ├── core/     test_status_result.cpp test_dtype.cpp test_shape_tensor_view.cpp
│   │             test_allocator_arena.cpp test_logging.cpp
│   ├── loader/   test_safetensors.cpp test_weight_store.cpp test_model_config.cpp
│   ├── backend/  test_cpu_basic_ops.cpp test_cpu_rope_kv.cpp test_cpu_attention.cpp
│   │             test_cpu_sample.cpp test_paged_kv_cache.cpp
│   ├── tokenizer/ test_pretokenizer.cpp test_tokenizer_synthetic.cpp
│   ├── models/   test_llama_family_tiny.cpp test_forward_noalloc.cpp
│   ├── runtime/  test_generator.cpp
│   ├── apps/     test_cli_args.cpp
│   ├── golden/   test_dtype_golden.cpp test_tokenizer_golden.cpp test_tiny_golden.cpp
│   │             test_real_model_golden.cpp
│   └── cuda/     test_cuda_probe.cpp
├── python/
│   ├── requirements-golden.txt
│   └── ignis_tools/  __init__.py gen_golden.py tokenizer_corpus.py
└── scripts/
    ├── sync_h100.sh  fetch_deps.sh  h100_preflight.sh
    ├── check_forbidden_features.sh  run_m0_acceptance.sh
```

---

## 2. 构建系统（逐字内容）

### 2.1 `CMakeLists.txt`

```cmake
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
option(IGNIS_ENABLE_ASAN "Build with AddressSanitizer" OFF)
option(IGNIS_ENABLE_UBSAN "Build with UndefinedBehaviorSanitizer" OFF)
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
include(Deps)
include(IgnisCuda)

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

ignis_add_library(ignis_backend
  SOURCES src/backend/backend.cpp src/backend/sampling.cpp src/backend/paged_kv_cache.cpp
          src/backend/cpu_ref/cpu_ref_backend.cpp src/backend/cpu_ref/validate.cpp
          src/backend/cpu_ref/embedding.cpp src/backend/cpu_ref/rmsnorm.cpp
          src/backend/cpu_ref/rope_kv.cpp src/backend/cpu_ref/attention.cpp
          src/backend/cpu_ref/gemm.cpp src/backend/cpu_ref/activation.cpp
          src/backend/cpu_ref/sample.cpp
  PUBLIC_DEPS ignis_core)

ignis_add_library(ignis_loader
  SOURCES src/models/loader/mapped_file.cpp src/models/loader/safetensors.cpp
          src/models/loader/safetensors_writer.cpp src/models/loader/weight_store.cpp
          src/models/loader/model_config.cpp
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
  PUBLIC_DEPS ignis_core ignis_backend ignis_loader)

ignis_add_library(ignis_runtime
  SOURCES src/runtime/generator.cpp
  PUBLIC_DEPS ignis_models)

ignis_add_library(ignis_synthetic
  SOURCES src/models/synthetic/tiny_model.cpp
  PUBLIC_DEPS ignis_core ignis_loader
  PRIVATE_DEPS ignis::nlohmann_json)

if(IGNIS_ENABLE_CUDA)
  ignis_add_library(ignis_cuda_probe
    SOURCES src/backend/cuda/cuda_probe.cu
    PUBLIC_DEPS ignis_core CUDA::cudart_static
    PRIVATE_DEPS ignis::cuda_options)
endif()

if(IGNIS_BUILD_APPS)
  ignis_add_library(ignis_cli_args
    SOURCES apps/ignis_cli/args.cpp
    PUBLIC_DEPS ignis_core ignis_backend)
  target_include_directories(ignis_cli_args PUBLIC "${PROJECT_SOURCE_DIR}/apps")
  add_executable(ignis_cli apps/ignis_cli/main.cpp)
  target_link_libraries(ignis_cli PRIVATE ignis_cli_args ignis_runtime ignis_tokenizer ignis_synthetic)
  ignis_target_defaults(ignis_cli)
endif()

if(IGNIS_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
```

### 2.2 `cmake/IgnisCompile.cmake`

```cmake
include_guard(GLOBAL)

foreach(_v CMAKE_CXX_FLAGS CMAKE_C_FLAGS CMAKE_EXE_LINKER_FLAGS CMAKE_SHARED_LINKER_FLAGS)
  if("${${_v}}" MATCHES "static-libstdc\\+\\+|static-libgcc|ffast-math|Ofast")
    message(FATAL_ERROR "${_v} contains a forbidden flag: '${${_v}}' "
      "(devtoolset-11 already links libstdc++_nonshared.a statically; fast-math breaks determinism)")
  endif()
endforeach()

# Deterministic CPU floating point.
add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-ffp-contract=off;-fno-fast-math>")
add_compile_definitions(
  "$<$<CONFIG:Debug>:IGNIS_DEBUG_POISON=1>"
  "$<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CXX>>:_GLIBCXX_ASSERTIONS>")

set(_ignis_san "")
if(IGNIS_ENABLE_ASAN)
  list(APPEND _ignis_san address)
endif()
if(IGNIS_ENABLE_UBSAN)
  list(APPEND _ignis_san undefined)
endif()
if(_ignis_san)
  if(IGNIS_ENABLE_CUDA)
    message(FATAL_ERROR "Sanitizers + CUDA unsupported in M0; use preset linux-cpu-debug")
  endif()
  list(JOIN _ignis_san "," _ignis_san_csv)
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:C,CXX>:-fsanitize=${_ignis_san_csv};-fno-omit-frame-pointer;-fno-sanitize-recover=all>")
  add_link_options("-fsanitize=${_ignis_san_csv}")
  if(IGNIS_STATIC_SANITIZER_RUNTIME)
    if(IGNIS_ENABLE_ASAN)
      add_link_options(-static-libasan)
    endif()
    if(IGNIS_ENABLE_UBSAN)
      add_link_options(-static-libubsan)
    endif()
  endif()
endif()

set(IGNIS_CXX_WARNINGS
  -Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor -Woverloaded-virtual
  -Wimplicit-fallthrough -Wformat=2 -Wundef -Wmissing-declarations -Wold-style-cast)
# GCC 11 emits known false positives from libstdc++ inlining at -O2; keep visible, not fatal.
set(IGNIS_GCC_NONFATAL
  -Wno-error=stringop-overflow -Wno-error=array-bounds
  -Wno-error=maybe-uninitialized -Wno-error=restrict)

function(ignis_target_defaults target)
  target_compile_features(${target} PUBLIC cxx_std_20)
  target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${IGNIS_CXX_WARNINGS}>")
  if(IGNIS_WERROR)
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Werror>")
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${IGNIS_GCC_NONFATAL}>")
    endif()
  endif()
endfunction()
```

### 2.3 `cmake/Deps.cmake`

```cmake
include_guard(GLOBAL)
include(FetchContent)
set(FETCHCONTENT_QUIET OFF)

# Pinned; SHA256 of the GitHub archives computed 2026-12-06.
set(IGNIS_GTEST_VERSION 1.17.0)      # requires C++17, CMake >= 3.16; GCC 11 OK
set(IGNIS_GTEST_SHA256 65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c)
set(IGNIS_JSON_VERSION 3.12.0)
set(IGNIS_JSON_SHA256 42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa)
set(IGNIS_UTF8PROC_VERSION 2.10.0)   # Unicode 16.0, MIT
set(IGNIS_UTF8PROC_SHA256 6f4f1b639daa6dca9f80bc5db1233e9cbaa31a67790887106160b33ef743f136)

function(ignis_dep_url out_var cache_file remote_url)
  if(IGNIS_DEPS_CACHE AND EXISTS "${IGNIS_DEPS_CACHE}/${cache_file}")
    set(${out_var} "${IGNIS_DEPS_CACHE}/${cache_file}" PARENT_SCOPE)
  else()
    set(${out_var} "${remote_url}" PARENT_SCOPE)
  endif()
endfunction()

# nlohmann/json: header-only. SOURCE_SUBDIR points to a non-existent dir so its CMake project
# is NOT added (avoids cmake_minimum_required policy issues with CMake 4.x).
ignis_dep_url(_url "nlohmann-json-${IGNIS_JSON_VERSION}.tar.xz"
  "https://github.com/nlohmann/json/releases/download/v${IGNIS_JSON_VERSION}/json.tar.xz")
FetchContent_Declare(ignis_nlohmann_json
  URL "${_url}" URL_HASH SHA256=${IGNIS_JSON_SHA256}
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  SOURCE_SUBDIR _ignis_no_cmake)
FetchContent_MakeAvailable(ignis_nlohmann_json)
add_library(ignis_dep_nlohmann_json INTERFACE)
target_include_directories(ignis_dep_nlohmann_json SYSTEM INTERFACE
  "${ignis_nlohmann_json_SOURCE_DIR}/include")
target_compile_definitions(ignis_dep_nlohmann_json INTERFACE JSON_USE_IMPLICIT_CONVERSIONS=0)
add_library(ignis::nlohmann_json ALIAS ignis_dep_nlohmann_json)

# utf8proc: single C TU (utf8proc.c #includes utf8proc_data.c); built directly.
ignis_dep_url(_url "utf8proc-${IGNIS_UTF8PROC_VERSION}.tar.gz"
  "https://github.com/JuliaStrings/utf8proc/archive/refs/tags/v${IGNIS_UTF8PROC_VERSION}.tar.gz")
FetchContent_Declare(ignis_utf8proc
  URL "${_url}" URL_HASH SHA256=${IGNIS_UTF8PROC_SHA256}
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  SOURCE_SUBDIR _ignis_no_cmake)
FetchContent_MakeAvailable(ignis_utf8proc)
add_library(ignis_dep_utf8proc STATIC "${ignis_utf8proc_SOURCE_DIR}/utf8proc.c")
target_include_directories(ignis_dep_utf8proc SYSTEM PUBLIC "${ignis_utf8proc_SOURCE_DIR}")
target_compile_definitions(ignis_dep_utf8proc PUBLIC UTF8PROC_STATIC)
set_target_properties(ignis_dep_utf8proc PROPERTIES C_VISIBILITY_PRESET hidden)
add_library(ignis::utf8proc ALIAS ignis_dep_utf8proc)

if(IGNIS_BUILD_TESTS)
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  ignis_dep_url(_url "googletest-${IGNIS_GTEST_VERSION}.tar.gz"
    "https://github.com/google/googletest/archive/refs/tags/v${IGNIS_GTEST_VERSION}.tar.gz")
  FetchContent_Declare(ignis_googletest
    URL "${_url}" URL_HASH SHA256=${IGNIS_GTEST_SHA256}
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SYSTEM)                                   # CMake >= 3.25: headers as SYSTEM
  FetchContent_MakeAvailable(ignis_googletest)
endif()
```

### 2.4 `cmake/IgnisCuda.cmake`

```cmake
include_guard(GLOBAL)
if(NOT IGNIS_ENABLE_CUDA)
  return()
endif()
if(NOT CMAKE_CUDA_ARCHITECTURES)
  message(FATAL_ERROR "IGNIS_ENABLE_CUDA=ON requires CMAKE_CUDA_ARCHITECTURES "
                      "(presets: cuda-sm90 -> 90, cuda-portable -> 80;89;90)")
endif()
if(NOT CMAKE_CUDA_HOST_COMPILER)
  set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}" CACHE FILEPATH "nvcc host compiler" FORCE)
endif()
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_CUDA_RUNTIME_LIBRARY Static)   # avoid runtime dependence on conda's libcudart.so / RPATH
enable_language(CUDA)
if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.4)
  message(FATAL_ERROR "CUDA >= 12.4 required, found ${CMAKE_CUDA_COMPILER_VERSION}")
endif()
find_package(CUDAToolkit 12.4 REQUIRED)

add_library(ignis_cuda_options INTERFACE)
target_compile_options(ignis_cuda_options INTERFACE
  "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo;-Xcompiler=-fno-omit-frame-pointer;-Xcompiler=-Wall>")
add_library(ignis::cuda_options ALIAS ignis_cuda_options)
message(STATUS "Ignis CUDA: nvcc ${CMAKE_CUDA_COMPILER_VERSION}; archs=${CMAKE_CUDA_ARCHITECTURES}; host=${CMAKE_CUDA_HOST_COMPILER}")
# M1 note: wgmma/TMA need sm_90a. Verify that the installed CMake passes "90a" through before switching.
```

### 2.5 `CMakePresets.json`

```json
{
  "version": 6,
  "cmakeMinimumRequired": { "major": 3, "minor": 25, "patch": 0 },
  "configurePresets": [
    {
      "name": "h100-base",
      "hidden": true,
      "generator": "Ninja",
      "binaryDir": "${sourceDir}/build/${presetName}",
      "condition": { "type": "equals", "lhs": "${hostSystemName}", "rhs": "Linux" },
      "environment": {
        "CFLAGS": "", "CXXFLAGS": "", "CPPFLAGS": "", "LDFLAGS": "", "CUDAFLAGS": "",
        "CC": "/opt/rh/devtoolset-11/root/usr/bin/gcc",
        "CXX": "/opt/rh/devtoolset-11/root/usr/bin/g++"
      },
      "cacheVariables": {
        "CMAKE_C_COMPILER": "/opt/rh/devtoolset-11/root/usr/bin/gcc",
        "CMAKE_CXX_COMPILER": "/opt/rh/devtoolset-11/root/usr/bin/g++",
        "CMAKE_MAKE_PROGRAM": "/workdir1/root_conda/envs/ignis-cu124/bin/ninja",
        "CMAKE_C_COMPILER_LAUNCHER": "/workdir1/root_conda/envs/ignis-cu124/bin/ccache",
        "CMAKE_CXX_COMPILER_LAUNCHER": "/workdir1/root_conda/envs/ignis-cu124/bin/ccache",
        "IGNIS_DEPS_CACHE": "/workdir/ignis-deps",
        "IGNIS_WERROR": "ON"
      }
    },
    {
      "name": "linux-cpu-debug", "inherits": "h100-base",
      "displayName": "CPU Debug + ASan/UBSan (GCC 11.2.1)",
      "cacheVariables": { "CMAKE_BUILD_TYPE": "Debug", "IGNIS_ENABLE_ASAN": "ON",
                          "IGNIS_ENABLE_UBSAN": "ON", "IGNIS_ENABLE_CUDA": "OFF" }
    },
    {
      "name": "linux-cpu-release", "inherits": "h100-base",
      "displayName": "CPU RelWithDebInfo (GCC 11.2.1)",
      "cacheVariables": { "CMAKE_BUILD_TYPE": "RelWithDebInfo", "IGNIS_ENABLE_ASAN": "OFF",
                          "IGNIS_ENABLE_UBSAN": "OFF", "IGNIS_ENABLE_CUDA": "OFF" }
    },
    {
      "name": "cuda-sm90", "inherits": "linux-cpu-release",
      "displayName": "CUDA 12.4 SM90 (H100)",
      "cacheVariables": {
        "IGNIS_ENABLE_CUDA": "ON",
        "CMAKE_CUDA_COMPILER": "/workdir1/root_conda/envs/ignis-cu124/bin/nvcc",
        "CMAKE_CUDA_HOST_COMPILER": "/opt/rh/devtoolset-11/root/usr/bin/g++",
        "CMAKE_CUDA_COMPILER_LAUNCHER": "/workdir1/root_conda/envs/ignis-cu124/bin/ccache",
        "CMAKE_CUDA_ARCHITECTURES": "90",
        "CUDAToolkit_ROOT": "/workdir1/root_conda/envs/ignis-cu124"
      }
    },
    {
      "name": "cuda-portable", "inherits": "cuda-sm90",
      "displayName": "CUDA 12.4 SM80/89/90 (A100/L40S/H100)",
      "cacheVariables": { "CMAKE_CUDA_ARCHITECTURES": "80;89;90" }
    }
  ],
  "buildPresets": [
    { "name": "linux-cpu-debug",   "configurePreset": "linux-cpu-debug",   "jobs": 48 },
    { "name": "linux-cpu-release", "configurePreset": "linux-cpu-release", "jobs": 48 },
    { "name": "cuda-sm90",         "configurePreset": "cuda-sm90",         "jobs": 48 },
    { "name": "cuda-portable",     "configurePreset": "cuda-portable",     "jobs": 48 }
  ],
  "testPresets": [
    {
      "name": "linux-cpu-debug", "configurePreset": "linux-cpu-debug",
      "output": { "outputOnFailure": true },
      "execution": { "jobs": 32, "noTestsAction": "error", "timeout": 900 },
      "filter": { "exclude": { "label": "slow|cuda" } },
      "environment": {
        "ASAN_OPTIONS": "detect_leaks=1:abort_on_error=1:detect_stack_use_after_return=1:check_initialization_order=1:strict_init_order=1:strict_string_checks=1",
        "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
        "IGNIS_LOG_LEVEL": "warn",
        "IGNIS_GOLDEN_DIR": "/workdir/ignis-golden"
      }
    },
    {
      "name": "linux-cpu-debug-noleak", "inherits": "linux-cpu-debug",
      "environment": {
        "ASAN_OPTIONS": "detect_leaks=0:abort_on_error=1:detect_stack_use_after_return=1:check_initialization_order=1:strict_init_order=1:strict_string_checks=1"
      }
    },
    {
      "name": "linux-cpu-release", "configurePreset": "linux-cpu-release",
      "output": { "outputOnFailure": true },
      "execution": { "jobs": 32, "noTestsAction": "error", "timeout": 1800 },
      "filter": { "exclude": { "label": "cuda" } },
      "environment": { "IGNIS_LOG_LEVEL": "warn", "IGNIS_GOLDEN_DIR": "/workdir/ignis-golden" }
    },
    {
      "name": "m0-acceptance", "inherits": "linux-cpu-release",
      "environment": { "IGNIS_REQUIRE_GOLDEN": "1" }
    },
    {
      "name": "cuda-sm90", "configurePreset": "cuda-sm90",
      "output": { "outputOnFailure": true },
      "execution": { "jobs": 16, "noTestsAction": "error", "timeout": 1800 },
      "filter": { "exclude": { "label": "slow" } },
      "environment": { "IGNIS_LOG_LEVEL": "warn", "IGNIS_GOLDEN_DIR": "/workdir/ignis-golden" }
    }
  ]
}
```

Modal 平台的预设留到之后的里程碑再加（`modal-*` 预设沿用同一模式）。M0 只有 H100 这一台构建机。

### 2.6 `tests/CMakeLists.txt`

```cmake
include(GoogleTest)

add_library(ignis_test_support STATIC
  support/test_env.cpp support/reference_ops.cpp support/tiny_fixtures.cpp)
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
  core/test_status_result.cpp core/test_dtype.cpp core/test_shape_tensor_view.cpp
  core/test_allocator_arena.cpp core/test_logging.cpp)
ignis_add_gtest(ignis_test_loader LABEL unit SOURCES
  loader/test_safetensors.cpp loader/test_weight_store.cpp loader/test_model_config.cpp)
ignis_add_gtest(ignis_test_backend LABEL unit SOURCES
  backend/test_cpu_basic_ops.cpp backend/test_cpu_rope_kv.cpp backend/test_cpu_attention.cpp
  backend/test_cpu_sample.cpp backend/test_paged_kv_cache.cpp)
ignis_add_gtest(ignis_test_tokenizer LABEL unit LIBS ignis::tokenizer SOURCES
  tokenizer/test_pretokenizer.cpp tokenizer/test_tokenizer_synthetic.cpp)
ignis_add_gtest(ignis_test_models LABEL unit SOURCES models/test_llama_family_tiny.cpp)
ignis_add_gtest(ignis_test_noalloc LABEL unit SOURCES models/test_forward_noalloc.cpp)
ignis_add_gtest(ignis_test_runtime LABEL unit LIBS ignis::runtime ignis::tokenizer SOURCES
  runtime/test_generator.cpp)
ignis_add_gtest(ignis_test_golden LABEL golden LIBS ignis::tokenizer ignis::runtime SOURCES
  golden/test_dtype_golden.cpp golden/test_tokenizer_golden.cpp golden/test_tiny_golden.cpp)
ignis_add_gtest(ignis_test_golden_real LABEL slow TIMEOUT 1800
  LIBS ignis::tokenizer ignis::runtime SOURCES golden/test_real_model_golden.cpp)

if(IGNIS_BUILD_APPS)
  ignis_add_gtest(ignis_test_cli_args LABEL unit LIBS ignis::cli_args SOURCES apps/test_cli_args.cpp)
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
```

### 2.7 GCC 11.2.1、CentOS 7、CUDA 12.4 的特殊情况（已在上面的文件里处理）

| 情况 | 处理方式 |
|---|---|
| devtoolset 的 `libstdc++.so` 是一个链接脚本：`INPUT(/usr/lib64/libstdc++.so.6 -lstdc++_nonshared)` | **禁止** `-static-libstdc++`（IgnisCompile 会报错）。验收检查：release 版 `ignis_cli` 依赖的符号版本应满足 `GLIBCXX_* ≤ 3.4.19`、`GLIBC_* ≤ 2.17` |
| conda 激活时会注入 `CXXFLAGS/LDFLAGS/CC/CXX` | 在预设的 `environment` 里清空或覆盖；编译器和工具都写绝对路径 |
| glibc < 2.34 时 std::mutex 可能悄悄变成空操作 | `Threads::Threads` 以 PUBLIC 方式链接到 `ignis_core` |
| 内核 `vm.mmap_rnd_bits=32` 时 GCC 11 的 libasan 会出 `DEADLYSIGNAL` 随机崩溃 | 预检读取该值；如果是 32，用 `setarch x86_64 -R ctest ...` 运行（personality 设置会被子进程继承；gtest 发现阶段在 PRE_TEST 运行） |
| 运行时找不到 libasan.so.6 / libubsan | 预检会编译并实际运行一个带 sanitizer 的程序；退路是 `-DIGNIS_STATIC_SANITIZER_RUNTIME=ON` |
| 容器里 LSan 需要 ptrace | 预检用一个故意泄漏的程序测试；不行就用 `linux-cpu-debug-noleak` 测试预设 |
| GCC 11 在 -O2 下的误报警告 | 把 `stringop-overflow/array-bounds/maybe-uninitialized/restrict` 降为非致命 |
| 依赖的头文件触发 `-Wold-style-cast/-Wundef` | GTest 用 `SYSTEM`，nlohmann 和 utf8proc 的 include 目录也设为 `SYSTEM` |
| CMake 4.x 下旧依赖的策略问题 | nlohmann 和 utf8proc 不执行它们自己的 CMakeLists |
| conda 的 cudart 和 RPATH | 静态链接 cudart；nvcc 的 host 编译器固定为 devtoolset g++ |

---

## 3. 公共 API（逐字签名与不变量）

所有头文件都以 `#pragma once` 开头，放在 `namespace ignis` 下。

### 3.1 `core/macros.h`、`core/str_cat.h`

```cpp
// macros.h
#define IGNIS_CONCAT_INNER(a, b) a##b
#define IGNIS_CONCAT(a, b) IGNIS_CONCAT_INNER(a, b)
#define IGNIS_RETURN_IF_ERROR(expr)                                   \
  do {                                                                \
    ::ignis::Status _ignis_st = (expr);                               \
    if (!_ignis_st.ok()) [[unlikely]] return _ignis_st;               \
  } while (0)
#define IGNIS_ASSIGN_OR_RETURN(lhs, rexpr) \
  IGNIS_ASSIGN_OR_RETURN_IMPL(IGNIS_CONCAT(_ignis_res_, __LINE__), lhs, rexpr)
#define IGNIS_ASSIGN_OR_RETURN_IMPL(tmp, lhs, rexpr)                  \
  auto tmp = (rexpr);                                                 \
  if (!tmp.ok()) [[unlikely]] return std::move(tmp).status();         \
  lhs = std::move(tmp).value()
namespace ignis::detail {
[[noreturn]] void check_fail(const char* cond, const char* file, int line, std::string_view msg);
}
#define IGNIS_CHECK(cond) \
  do { if (!(cond)) [[unlikely]] ::ignis::detail::check_fail(#cond, __FILE__, __LINE__, {}); } while (0)
#define IGNIS_CHECK_MSG(cond, ...) \
  do { if (!(cond)) [[unlikely]] ::ignis::detail::check_fail(#cond, __FILE__, __LINE__, \
       ::ignis::str_cat(__VA_ARGS__)); } while (0)
#ifdef NDEBUG
#define IGNIS_DCHECK(cond) ((void)sizeof(!(cond)))
#else
#define IGNIS_DCHECK(cond) IGNIS_CHECK(cond)
#endif

// str_cat.h — replaces <format>. ostringstream imbued with std::locale::classic().
template <class... Args> std::string str_cat(const Args&... args);
```

### 3.2 `core/status.h`、`core/result.h`

```cpp
enum class StatusCode : uint8_t {
  kOk = 0, kInvalidArgument = 1, kNotFound = 2, kOutOfRange = 3, kResourceExhausted = 4,
  kUnimplemented = 5, kInternal = 6, kIoError = 7, kDataLoss = 8, kFailedPrecondition = 9 };
std::string_view status_code_name(StatusCode code) noexcept;   // "OK", "INVALID_ARGUMENT", ...

class [[nodiscard]] Status {
 public:
  Status() noexcept = default;                       // OK; never allocates
  Status(StatusCode code, std::string message);      // IGNIS_CHECK(code != kOk)
  static Status OK() noexcept { return Status(); }
  bool ok() const noexcept { return code_ == StatusCode::kOk; }
  StatusCode code() const noexcept { return code_; }
  const std::string& message() const noexcept { return message_; }
  std::string to_string() const;                     // "OK" | "NOT_FOUND: msg"
  Status& with_context(std::string_view ctx);        // message = ctx + ": " + message; no-op if ok
  friend bool operator==(const Status&, const Status&) = default;
 private:
  StatusCode code_ = StatusCode::kOk;
  std::string message_;
};
Status invalid_argument(std::string m);  Status not_found(std::string m);
Status out_of_range(std::string m);      Status resource_exhausted(std::string m);
Status unimplemented(std::string m);     Status internal_error(std::string m);
Status io_error(std::string m);          Status data_loss(std::string m);
Status failed_precondition(std::string m);
std::ostream& operator<<(std::ostream& os, const Status& s);

template <class T>
class [[nodiscard]] Result {
  static_assert(!std::is_reference_v<T> && !std::is_same_v<std::remove_cv_t<T>, Status>);
 public:
  Result(T value);                                   // implicit
  Result(Status status);                             // implicit; IGNIS_CHECK(!status.ok())
  bool ok() const noexcept;
  Status status() const&;  Status status() &&;       // OK if holds value
  T& value() &;  const T& value() const&;  T&& value() &&;   // IGNIS_CHECK(ok())
  T* operator->();  const T* operator->() const;
  T& operator*() &;  const T& operator*() const&;
 private:
  std::variant<Status, T> v_;
};
```

### 3.3 `core/dtype.h`

```cpp
enum class DType : uint8_t { kF32 = 0, kF16 = 1, kBF16 = 2, kF64 = 3, kI8 = 4, kU8 = 5,
                             kI16 = 6, kI32 = 7, kI64 = 8, kBool = 9 };
constexpr size_t dtype_size(DType dt) noexcept;
std::string_view dtype_name(DType dt) noexcept;        // safetensors spelling: F32 F16 BF16 F64 I8 U8 I16 I32 I64 BOOL
Result<DType> dtype_from_name(std::string_view name);  // F8_*/U16/U32/U64/C64 → kUnimplemented; unknown → kInvalidArgument
constexpr bool dtype_is_float(DType dt) noexcept;

struct f16_t  { uint16_t bits; };
struct bf16_t { uint16_t bits; };
template <class T> struct DTypeOf;   // float, double, int8_t, uint8_t, int16_t, int32_t, int64_t, bool, f16_t, bf16_t
template <class T> inline constexpr DType dtype_of_v = DTypeOf<T>::value;

// Inline (hot loops). Exact semantics:
inline float bf16_bits_to_f32(uint16_t b) noexcept;   // bit_cast<float>(uint32_t(b) << 16), exact
inline uint16_t f32_to_bf16_bits(float f) noexcept;   // RNE; NaN → 0x7FC0 (matches c10::BFloat16); overflow rounds to ±inf
inline float f16_bits_to_f32(uint16_t h) noexcept;    // exact; subnormals; ±inf; NaN payload shifted
inline uint16_t f32_to_f16_bits(float f) noexcept;    // IEEE RNE incl. subnormal range; > 65519.99… → ±inf; NaN → sign|0x7E00
Status convert_to_f32(const void* src, DType src_dtype, float* dst, size_t n) noexcept;  // F32/F16/BF16/F64
Status convert_from_f32(const float* src, DType dst_dtype, void* dst, size_t n) noexcept; // F32/F16/BF16/F64
```

Kernel 必须在**最内层循环之外**按 dtype 分派，例如 `template <class W> void gemm_impl(...)`。

### 3.4 `core/device.h`、`core/shape.h`、`core/tensor_view.h`

```cpp
enum class DeviceType : uint8_t { kCpu = 0, kCuda = 1 };
struct Device {
  DeviceType type = DeviceType::kCpu;
  int16_t index = 0;
  static constexpr Device cpu() noexcept { return {}; }
  static constexpr Device cuda(int16_t i) noexcept { return {DeviceType::kCuda, i}; }
  friend constexpr bool operator==(Device, Device) noexcept = default;
  std::string to_string() const;                       // "cpu:0" / "cuda:1"
};

inline constexpr int kMaxRank = 6;
class Shape {
 public:
  constexpr Shape() noexcept = default;                 // rank 0, numel 1
  Shape(std::initializer_list<int64_t> dims);           // IGNIS_CHECK: rank<=6, dims>=0, no numel overflow
  static Result<Shape> from_dims(std::span<const int64_t> dims);   // same checks → kInvalidArgument
  int rank() const noexcept;
  int64_t dim(int i) const;                             // i in [-rank, rank); negative from end; IGNIS_CHECK
  int64_t operator[](int i) const { return dim(i); }
  std::span<const int64_t> dims() const noexcept;
  int64_t numel() const noexcept;
  std::string to_string() const;                        // "[2, 3]"
  friend bool operator==(const Shape& a, const Shape& b) noexcept;   // unused slots always 0
 private:
  std::array<int64_t, kMaxRank> dims_{};
  int32_t rank_ = 0;
};

// Non-owning, possibly strided view. Strides in ELEMENTS. Never owns memory.
class TensorView {
 public:
  TensorView() noexcept = default;                      // !defined(); used for optional op args
  static Result<TensorView> make(void* data, DType dtype, Shape shape, Device device = Device::cpu());
  static Result<TensorView> make_strided(void* data, DType dtype, Shape shape,
                                         std::span<const int64_t> strides, Device device = Device::cpu());
  // make*: data must be non-null unless numel()==0; data % dtype_size == 0 else kInvalidArgument.
  bool defined() const noexcept { return defined_; }
  void* data() const noexcept { return data_; }
  template <class T> T* data_as() const;                // IGNIS_CHECK(dtype_of_v<T> == dtype_)
  DType dtype() const noexcept;  const Shape& shape() const noexcept;  Device device() const noexcept;
  int rank() const noexcept;  int64_t dim(int i) const;  int64_t stride(int i) const;
  std::span<const int64_t> strides() const noexcept;
  int64_t numel() const noexcept;
  size_t nbytes() const noexcept;                       // numel * dtype_size (contiguous meaning)
  bool is_contiguous() const noexcept;                  // row-major dense
  Result<TensorView> reshape(Shape s) const;            // requires contiguous && same numel
  Result<TensorView> slice(int dim, int64_t begin, int64_t end) const;   // [begin, end)
  Result<TensorView> select(int dim, int64_t index) const;               // drops dim
  std::string to_string() const;
 private:
  void* data_ = nullptr; DType dtype_ = DType::kF32; Shape shape_;
  std::array<int64_t, kMaxRank> strides_{}; Device device_{}; bool defined_ = false;
};
```

只读权重的 view 指向一段 `PROT_READ` 映射；往里写会直接段错误，这是**有意为之**的。

### 3.5 `core/allocator.h`、`core/buffer.h`、`core/arena.h`

```cpp
inline constexpr size_t kDefaultAlignment = 64;
class Allocator {
 public:
  virtual ~Allocator() = default;
  // bytes==0 → returns nullptr with OK. alignment must be power of 2 and >= alignof(max_align_t).
  virtual Result<void*> allocate(size_t bytes, size_t alignment) = 0;
  virtual void deallocate(void* p, size_t bytes, size_t alignment) noexcept = 0;  // p==nullptr → no-op
  virtual Device device() const noexcept = 0;
  virtual std::string_view name() const noexcept = 0;
};
class CpuAllocator final : public Allocator {   // ::operator new(bytes, align_val_t, nothrow) → null ⇒ kResourceExhausted
 public:
  static CpuAllocator& global() noexcept;
  Result<void*> allocate(size_t bytes, size_t alignment) override;
  void deallocate(void* p, size_t bytes, size_t alignment) noexcept override;
  Device device() const noexcept override { return Device::cpu(); }
  std::string_view name() const noexcept override { return "cpu"; }
  size_t bytes_in_use() const noexcept;  size_t peak_bytes() const noexcept;   // std::atomic counters
};

class Buffer {                       // RAII, move-only
 public:
  Buffer() noexcept = default;
  static Result<Buffer> allocate(Allocator& alloc, size_t bytes, size_t alignment = kDefaultAlignment);
  Buffer(Buffer&&) noexcept;  Buffer& operator=(Buffer&&) noexcept;
  Buffer(const Buffer&) = delete;  Buffer& operator=(const Buffer&) = delete;
  ~Buffer();
  void* data() const noexcept;  size_t size() const noexcept;  Device device() const noexcept;
  Result<TensorView> view(DType dtype, Shape shape, size_t byte_offset = 0) const;  // bounds-checked
  void reset() noexcept;
 private:
  Allocator* alloc_ = nullptr; void* data_ = nullptr; size_t size_ = 0, alignment_ = 0;
};

class Arena {                        // bump allocator over one Buffer; never grows; move-only
 public:
  struct Marker { size_t offset = 0; };
  static Result<Arena> create(Allocator& alloc, size_t capacity_bytes);
  Result<void*> allocate(size_t bytes, size_t alignment = kDefaultAlignment);   // kResourceExhausted w/ requested/used/capacity
  Result<TensorView> allocate_tensor(DType dtype, Shape shape);                 // contiguous, 64-aligned
  Marker mark() const noexcept;
  void reset_to(Marker m) noexcept;   // IGNIS_CHECK(m.offset <= used)
  void reset() noexcept;
  size_t used() const noexcept;  size_t capacity() const noexcept;  size_t high_water() const noexcept;
 private:
  Buffer storage_; size_t offset_ = 0, high_water_ = 0;
};
class ArenaScope {                   // restores mark on destruction (success or error path)
 public:
  explicit ArenaScope(Arena& a) noexcept;  ~ArenaScope();
  ArenaScope(const ArenaScope&) = delete;  ArenaScope& operator=(const ArenaScope&) = delete;
 private:
  Arena& arena_; Arena::Marker mark_;
};
```

在 ASan 下（`__SANITIZE_ADDRESS__`，宏定义在 `src/core/asan.h`）：Arena 创建时和 `reset_to` 之后，把 `[offset, capacity)` 区间 poison 掉；`allocate` 时 unpoison 对应区域。这样 reset 之后再用旧 view 会被 ASan 抓到。只对 CPU 设备生效。

### 3.6 `core/logging.h`

```cpp
enum class LogLevel : uint8_t { kTrace, kDebug, kInfo, kWarn, kError, kFatal };
void set_log_level(LogLevel level) noexcept;
LogLevel log_level() noexcept;                       // init once from $IGNIS_LOG_LEVEL (trace|debug|info|warn|error), default info
Result<LogLevel> parse_log_level(std::string_view s);
inline bool log_enabled(LogLevel l) noexcept;        // relaxed atomic load
void log_message(LogLevel level, const char* file, int line, std::string_view msg);
// line: "[W 2026-12-06T10:00:00.123Z 12345 llama_family.cpp:42] msg\n"; UTC via clock_gettime+gmtime_r;
// tid via syscall(SYS_gettid); one ::write(2, …) per line under a mutex. kFatal → abort().
#define IGNIS_LOG(level, ...)                                                        \
  do { if (::ignis::log_enabled(::ignis::LogLevel::level))                            \
         ::ignis::log_message(::ignis::LogLevel::level, __FILE__, __LINE__,           \
                              ::ignis::str_cat(__VA_ARGS__)); } while (0)
// Usage: IGNIS_LOG(kInfo, "loaded ", n, " tensors");
```

### 3.7 后端：`attention_metadata.h`、`sampling.h`、`paged_kv_cache.h`、`backend.h`、`cpu_ref_backend.h`

```cpp
// attention_metadata.h — flattened varlen batch (prefill, decode, chunked prefill, mixed).
struct AttentionMetadata {
  int32_t num_seqs = 0;         // B
  int32_t num_tokens = 0;       // T = query_start_loc[B]
  int32_t max_query_len = 0;
  int32_t max_seq_len = 0;      // max(seq_lens)
  TensorView query_start_loc;   // I32 [B+1]; [0]=0; non-decreasing; [B]=T
  TensorView seq_lens;          // I32 [B]; KV length AFTER this step's writes (= ctx_b + q_len_b)
  TensorView block_tables;      // I32 [B, max_blocks_per_seq]; entries beyond ceil(seq_len/BS) ignored
  TensorView slot_mapping;      // I32 [T]; = block_tables[b][pos/BS]*BS + pos%BS; -1 ⇒ skip KV write
  TensorView positions;         // I32 [T]; token j of seq b: pos = seq_lens[b] - q_len_b + j
};

// sampling.h
struct SamplingParams { float temperature = 0.f; int32_t top_k = 0; float top_p = 1.f; uint64_t seed = 0; };
uint64_t splitmix64(uint64_t x) noexcept;
double sampling_uniform(uint64_t seed, uint64_t step) noexcept;  // ((splitmix64(seed ^ splitmix64(step)) >> 11) * 0x1p-53) ∈ [0,1)

// paged_kv_cache.h
struct KvCacheConfig {
  int32_t num_layers = 0, num_blocks = 0, block_size = 16, num_kv_heads = 0, head_dim = 0;
  DType dtype = DType::kF32;                                      // M0: F32 only
};
class PagedKvCache {             // one Buffer, layout [L][2(K,V)][NB][BS][Hkv][D]; move-only
 public:
  static Result<PagedKvCache> create(Allocator& alloc, const KvCacheConfig& cfg);
  // IGNIS_DEBUG_POISON: fill with quiet NaN so reads of never-written slots poison logits.
  const KvCacheConfig& config() const noexcept;
  TensorView k(int32_t layer) const;   // F32 [NB, BS, Hkv, D] contiguous; IGNIS_CHECK layer range
  TensorView v(int32_t layer) const;
  Result<int32_t> allocate_block();    // LIFO free list; fresh cache yields 0,1,2,…; empty → kResourceExhausted
  Status free_block(int32_t block);    // out of range / double free → kInvalidArgument
  int32_t num_free_blocks() const noexcept;
  size_t bytes() const noexcept;
 private:
  KvCacheConfig cfg_; Buffer storage_; std::vector<int32_t> free_; std::vector<uint8_t> in_use_;
};
```

```cpp
// backend.h — every op validates device/dtype/shape/strides/aliasing and returns kInvalidArgument
// (or the code listed). No op allocates. "row-strided" = rank-2, stride(1)==1, stride(0)>=dim(1).
class Backend {
 public:
  virtual ~Backend() = default;
  virtual std::string_view name() const noexcept = 0;
  virtual Device device() const noexcept = 0;

  // ids I32 [T]; table {F32,BF16,F16} [V,H] row-strided; out F32 [T,H] contiguous.
  // out[t,:] = float(table[ids[t],:]). id<0||id>=V → kOutOfRange. (Also used as F32 row-gather.)
  virtual Status embedding(const TensorView& ids, const TensorView& table, const TensorView& out) = 0;

  // x F32 [T,H] contiguous; residual F32 [T,H] contiguous or !defined(); weight {F32,BF16,F16} [H];
  // out F32 [T,H]. If residual defined: residual[t,i] = residual[t,i] + x[t,i] (fp32, in place), r = residual;
  // else r = x. inv = 1.0 / std::sqrt(mean_i(double(r)^2) + double(eps));
  // out[t,i] = float(double(r[t,i]) * inv) * float(w[i])   (final multiply in fp32, as HF).
  // Aliasing: out may == x; out must not overlap residual/weight; residual must not overlap x.
  virtual Status rmsnorm_residual(const TensorView& x, const TensorView& residual,
                                  const TensorView& weight, float eps, const TensorView& out) = 0;

  // qkv F32 [T,(Hq+2Hkv)*D] row-strided, per row [q | k | v]. q_norm_w/k_norm_w {F32,BF16,F16} [D],
  // both defined (Qwen3) or both !defined(). rope_cos/rope_sin F32 [max_pos, D/2] contiguous.
  // q_out F32 [T,Hq,D] contiguous; k_cache/v_cache F32 [NB,BS,Hkv,D] contiguous.
  // Per token t, per head: (1) if norm: per-head RMSNorm over D (same formula as above, eps=norm_eps);
  // (2) RoPE rotate_half (NeoX): for i<D/2, c=cos[pos,i], s=sin[pos,i], x0=x[i], x1=x[i+D/2]:
  //     y[i] = x0*c + (-x1)*s ;  y[i+D/2] = x1*c + x0*s   (fp32, no FMA)
  // (3) q→q_out[t]; k(normed+roped), v(raw) → cache[slot/BS][slot%BS] unless slot==-1.
  // pos∉[0,max_pos) → kOutOfRange; slot ≥ NB*BS → kOutOfRange. Hq, Hkv, D derived from shapes.
  virtual Status qk_norm_rope_kv_write(const TensorView& qkv, const TensorView& q_norm_w,
                                       const TensorView& k_norm_w, float norm_eps,
                                       const TensorView& rope_cos, const TensorView& rope_sin,
                                       const AttentionMetadata& meta, const TensorView& q_out,
                                       const TensorView& k_cache, const TensorView& v_cache) = 0;

  // Paged causal GQA. q F32 [T,Hq,D]; out F32 [T,Hq,D] contiguous, must not overlap q.
  // Token j of seq b (ctx_b = seq_lens[b]-q_len_b) attends kv positions p ∈ [0, ctx_b + j] inclusive.
  // kv_head = h / (Hq/Hkv). s_p = dot_f64(q,k_p) * double(scale); m = max s_p;
  // out = Σ exp(s_p-m) v_p / Σ exp(s_p-m), all double, p ascending, rounded once to float.
  // Validates: Hq % Hkv == 0; positions/slot_mapping consistent with seq_lens/block_tables;
  // ceil(seq_len/BS) <= block_tables.dim(1); block ids in [0,NB).
  virtual size_t attention_workspace_bytes(int32_t max_seq_len, int32_t num_q_heads) const noexcept = 0;
  virtual Status attention(const TensorView& q, const TensorView& k_cache, const TensorView& v_cache,
                           const AttentionMetadata& meta, float scale, const TensorView& workspace,
                           const TensorView& out) = 0;

  // a F32 [M,K] row-strided; w {F32,BF16,F16} [N,K] contiguous (HF Linear layout);
  // bias {F32,BF16,F16} [N] or !defined(); out F32 [M,N] row-strided, must not overlap a/w.
  // out[m,n] = float( Σ_{k ascending} double(a[m,k])*double(w[n,k]) + double(bias[n]) ).
  virtual Status gemm(const TensorView& a, const TensorView& w, const TensorView& bias,
                      const TensorView& out) = 0;

  // x F32 [T,2I] row-strided = [gate | up]; out F32 [T,I] contiguous, must not overlap x.
  // out[t,i] = float( g/(1+exp(-g)) * u ) with g,u as double.
  virtual Status silu_mul(const TensorView& x, const TensorView& out) = 0;

  // logits F32 [B,V] row-strided; params.size()==steps.size()==B; out_ids I32 [B].
  // Any non-finite logit → kDataLoss. Invalid params (temp<0/NaN, top_k<0, top_p∉(0,1]) → kInvalidArgument.
  virtual size_t sample_workspace_bytes(int32_t batch, int64_t vocab) const noexcept = 0;
  virtual Status sample(const TensorView& logits, std::span<const SamplingParams> params,
                        std::span<const uint64_t> steps, const TensorView& workspace,
                        const TensorView& out_ids) = 0;
};

// cpu_ref_backend.h
class CpuRefBackend final : public Backend { /* all overrides; single-threaded; bitwise deterministic */ };
std::unique_ptr<Backend> make_cpu_ref_backend();
```

**CPU 采样算法（规定死，便于复现）：**
1. 当 `temperature==0` 或 `top_k==1` 时取 argmax，平局取**最小下标**。
2. 否则在 workspace 里放 `int32 idx[V]`（`sample_workspace_bytes = V*4`，各行复用），用 `std::sort` 按（logit 降序，下标升序）排序（不分配内存）。
3. 如果 `0<top_k<V`，截取前 k 个。
4. 用 double 计算 `p_i = exp((l_i - l_max)/T)`，求和 Z。
5. 如果 `top_p<1`：沿排序顺序累加，保留最短的前缀，使其累积概率 `≥ top_p`（至少 1 个）。
6. 求保留部分的和 Z'；`target = sampling_uniform(seed, step) * Z'`；返回第一个满足 `acc > target` 的下标，找不到就返回最后一个保留项。

**CPU attention workspace：** `max_seq_len * sizeof(double)`。

### 3.8 模型：`model_config.h`

```cpp
enum class ModelArch : uint8_t { kLlama, kQwen2, kQwen3 };
enum class RopeType : uint8_t { kDefault, kLlama3 };
struct RopeConfig {
  RopeType type = RopeType::kDefault; double theta = 10000.0;
  double factor = 1.0, low_freq_factor = 1.0, high_freq_factor = 4.0;
  int64_t original_max_position_embeddings = 8192;
};
struct ModelConfig {
  ModelArch arch{}; std::string model_type;
  int64_t vocab_size = 0, hidden_size = 0, intermediate_size = 0, num_hidden_layers = 0,
          num_attention_heads = 0, num_key_value_heads = 0, head_dim = 0, max_position_embeddings = 0;
  double rms_norm_eps = 1e-6; RopeConfig rope;
  bool tie_word_embeddings = false, qkv_bias = false, qk_norm = false;
  std::optional<DType> declared_dtype;                 // "torch_dtype" or newer "dtype"; informational
  std::vector<int32_t> eos_token_ids; std::optional<int32_t> bos_token_id;
  static Result<ModelConfig> from_json_string(std::string_view json);
  static Result<ModelConfig> from_file(const std::filesystem::path& config_json);
  Status validate() const;   // all dims>0; heads%kv==0; head_dim even; 
  int64_t q_size() const noexcept { return num_attention_heads * head_dim; }
  int64_t kv_size() const noexcept { return num_key_value_heads * head_dim; }
};
```

`config.json` 的解析规则（已对照三个参考 config 核实）：

| 字段 | 规则 |
|---|---|
| 架构判定 | 看 `model_type`：`llama`→kLlama，`qwen2`→kQwen2，`qwen3`→kQwen3，其他→kUnimplemented |
| 必填字段 | `vocab_size hidden_size intermediate_size num_hidden_layers num_attention_heads`，缺失→kInvalidArgument |
| `num_key_value_heads` | 缺失或为 null 时取 `num_attention_heads` |
| `head_dim` | 缺失或为 null 时：llama/qwen2 取 `hidden/heads`，**qwen3 取 128**（Qwen3Config 的默认值）。Qwen3-0.6B 的 config 显式写了 `head_dim=128`，而 1024/16=64，两者不同，所以 `q_proj` 输出宽度必须用 `q_size()` |
| `rms_norm_eps` | 默认 1e-6 |
| `rope_theta` | 默认 10000；接受整数或浮点（Qwen3 写的是整数 1000000） |
| `rope_scaling` | null 或缺失→默认；读取 `rope_type`，没有则读 `type`：`"default"`→默认，`"llama3"`→读取 factor/low/high/original 四个字段；其他→kUnimplemented |
| `qkv_bias` | qwen2 **恒为 true**（Qwen2.5 的 config 里 `attention_bias` 为 null）；llama/qwen3 读 `attention_bias`，默认 false |
| `qk_norm` | 只有 qwen3 为 true |
| `tie_word_embeddings` | 默认 false |
| `hidden_act` | 必须是 `"silu"`，否则 kUnimplemented |
| `mlp_bias` | 为 true 时 kUnimplemented |
| `use_sliding_window` | 为 true 时 kUnimplemented |
| `eos_token_id` | 可以是整数或列表 |

### 3.9 加载器：`safetensors.h`、`weight_store.h`

```cpp
struct TensorInfo { std::string name; DType dtype; Shape shape; uint64_t begin = 0, end = 0; };

class SafetensorsFile {                    // move-only; owns MappedFile (PROT_READ, MAP_PRIVATE)
 public:
  static Result<SafetensorsFile> open(const std::filesystem::path& path);
  const std::vector<TensorInfo>& tensors() const noexcept;            // sorted by name
  const TensorInfo* find(std::string_view name) const noexcept;
  const std::map<std::string, std::string>& metadata() const noexcept;
  Result<TensorView> view(std::string_view name) const;               // zero-copy; misaligned → kFailedPrecondition
  const std::byte* data_base() const noexcept;  size_t data_size() const noexcept;
  const std::filesystem::path& path() const noexcept;
};

class SafetensorsWriter {
 public:
  Status add(std::string name, DType dtype, Shape shape, std::span<const std::byte> bytes);  // copies; size check; dup → kInvalidArgument
  void set_metadata(std::string key, std::string value);
  Status write(const std::filesystem::path& path) const;
  // header: JSON with keys sorted, padded with ' ' so (8 + N) % 8 == 0; data order: (dtype_size desc, name asc);
  // writes path+".tmp" then rename().
};

class WeightStore {                       // immutable after open; share via shared_ptr
 public:
  // dir/model.safetensors.index.json if present (weight_map), else dir/model.safetensors.
  static Result<std::shared_ptr<const WeightStore>> open_dir(const std::filesystem::path& dir);
  static Result<std::shared_ptr<const WeightStore>> open_files(std::span<const std::filesystem::path> files);
  bool contains(std::string_view name) const noexcept;
  Result<TensorView> get(std::string_view name) const;     // kNotFound with name
  std::vector<std::string> names() const;
  size_t num_aligned_copies() const noexcept;              // tensors copied because misaligned
};
```

**safetensors 校验（任何一条不满足都返回 `kDataLoss`，并注明文件路径和张量名）：**
- 文件 ≥ 8 字节；头部长度 `N` 是小端 u64，范围 `1 ≤ N ≤ 100'000'000`，且 `8+N ≤ file_size`。
- 头部 JSON 是对象；`__metadata__` 可选，必须是 string→string 映射。
- 每个条目恰好包含 `dtype`、`shape`、`data_offsets` 三个键。shape 元素和偏移量必须 `is_number_unsigned()`。
- `end-begin == numel*dtype_size`，用 `__builtin_mul_overflow` 检查溢出。
- 按 begin 排序后：第一个 begin 为 0，每个 begin 等于前一个的 end，最后一个 end 等于 `data_size`（与官方实现一样，不允许空洞或重叠）。
- 零元素张量允许 `begin==end`。

**WeightStore 规则：**
- index 里的 shard 文件名必须是不含 `/` 和 `..` 的纯文件名，否则 `kInvalidArgument`。
- 每个 shard 只打开一次。
- 每个 `weight_map` 条目必须真的出现在对应 shard 里，否则 `kDataLoss`。
- 同一张量名出现在两个 shard 里→`kDataLoss`。
- **misaligned 的张量在 `open_*` 时一次性复制**到对齐的 `Buffer` 里（打 warn 日志），所以 `get()` 是纯 const 操作，不会分配内存。

### 3.10 `rope.h`、`causal_lm.h`、`llama_family.h`

```cpp
// rope.h — mirrors HF fp32 recipe exactly.
std::vector<float> compute_inv_freq(const ModelConfig& cfg);
//  default: inv[i] = 1.0f / powf(float(theta), float(2*i) / float(D)),  i in [0, D/2)
//  llama3 (all float32, as HF _compute_llama3_parameters):
//    low_wl = orig/low_ff; high_wl = orig/high_ff; wl = 2π/inv;
//    inv_l = wl > low_wl ? inv/factor : inv;
//    smooth = (orig/wl - low_ff)/(high_ff - low_ff);
//    smoothed = (1-smooth)*inv_l/factor + smooth*inv_l;
//    medium = !(wl < high_wl) && !(wl > low_wl);  result = medium ? smoothed : inv_l
struct RopeTables { Buffer storage; TensorView cos, sin; };   // F32 [max_seq_len, D/2]
Result<RopeTables> build_rope_tables(const ModelConfig& cfg, int32_t max_seq_len, Allocator& alloc);
//  angle = float(pos) * inv[i] (fp32);  cos = std::cos(angle), sin = std::sin(angle) (float overloads)

// causal_lm.h
struct RuntimeLimits { int32_t max_num_tokens = 512; int32_t max_num_seqs = 4; int32_t max_seq_len = 2048; };
struct ForwardBatch {
  TensorView token_ids;          // I32 [T]
  AttentionMetadata attn;
  TensorView logits_indices;     // I32 [L], rows in [0,T), output order; 1 <= L <= T
};
class CausalLM {
 public:
  virtual ~CausalLM() = default;
  virtual const ModelConfig& config() const noexcept = 0;
  virtual const RuntimeLimits& limits() const noexcept = 0;
  virtual size_t arena_bytes() const noexcept = 0;     // free bytes after mark, including alignment
  // logits_out F32 [L,V] contiguous (caller-owned). ZERO heap allocations on the success path.
  // All scratch from `arena`; arena restored to entry mark on return (ArenaScope).
  // T>max_num_tokens or B>max_num_seqs → kInvalidArgument; any seq_len>max_seq_len → kOutOfRange.
  virtual Status forward(const ForwardBatch& batch, PagedKvCache& kv, Arena& arena,
                         const TensorView& logits_out) = 0;
};

// llama_family.h
class LlamaFamilyModel final : public CausalLM {
 public:
  static Result<std::unique_ptr<LlamaFamilyModel>> load(
      const ModelConfig& cfg, std::shared_ptr<const WeightStore> weights, Backend& backend,
      const RuntimeLimits& limits, Allocator& alloc = CpuAllocator::global());
  static Result<std::unique_ptr<LlamaFamilyModel>> load_from_dir(
      const std::filesystem::path& dir, Backend& backend, const RuntimeLimits& limits);
  KvCacheConfig kv_cache_config(int32_t num_blocks, int32_t block_size) const noexcept;
  // + CausalLM overrides
};
```

**权重绑定**（加载时校验所有形状，任何不匹配→`kInvalidArgument`，并给出名字和期望/实际形状。缺失→`kNotFound`。多出来的张量（例如 `rotary_emb.inv_freq`）只打 debug 日志后忽略）：

| HF 名称 | 形状 | 备注 |
|---|---|---|
| `model.embed_tokens.weight` | [V,H] | |
| `model.layers.{l}.input_layernorm.weight` / `post_attention_layernorm.weight` | [H] | |
| `model.layers.{l}.self_attn.q_proj.weight` / `k_proj` / `v_proj` | [Hq·D,H] / [Hkv·D,H] ×2 | 当 `qkv_bias` 为真时还要有 `.bias` |
| `model.layers.{l}.self_attn.o_proj.weight` | [H,Hq·D] | 没有 bias |
| `model.layers.{l}.self_attn.q_norm.weight` / `k_norm.weight` | [D] | 仅 Qwen3 |
| `model.layers.{l}.mlp.gate_proj.weight` / `up_proj` / `down_proj` | [I,H] / [I,H] / [H,I] | |
| `model.norm.weight` | [H] | |
| `lm_head.weight` | [V,H] | tie 时**不读取**，直接用 embed_tokens；不 tie 时必须存在 |

**`forward()` 流程（`forward_plan.h` 是唯一的尺寸来源；`arena_bytes()` 取 `T=L=max_num_tokens` 时的 `plan.total_bytes`）：**

```
ArenaScope scope(arena); validate batch & limits (reads I32 metadata, no alloc)
R[T,H] X[T,H] QKV[T,Hq·D+2·Hkv·D] Q[T,Hq,D] AO[T,Hq·D] Y[T,H] GU[T,2I] A[T,I] G[L,H] WS[attn ws]
   (each 64-aligned from arena, in this order; total = Σ align_up(bytes,64))
embedding(token_ids, embed, R)
for l in 0..L-1:
  rmsnorm_residual(x = l==0 ? R : Y, residual = l==0 ? {} : R, input_norm[l], eps, out = X)
  gemm(X, q_w, q_b, QKV[:, 0:HqD]); gemm(X, k_w, k_b, QKV[:, HqD:HqD+HkvD]); gemm(X, v_w, v_b, QKV[:, HqD+HkvD:])
  qk_norm_rope_kv_write(QKV, q_norm?, k_norm?, eps, cos, sin, attn, Q, kv.k(l), kv.v(l))
  attention(Q, kv.k(l), kv.v(l), attn, scale = float(1.0/std::sqrt(double(D))), WS, AO as [T,Hq,D])
  gemm(AO, o_w, {}, Y)
  rmsnorm_residual(x = Y, residual = R, post_norm[l], eps, out = X)
  gemm(X, gate_w, {}, GU[:, 0:I]); gemm(X, up_w, {}, GU[:, I:2I]); silu_mul(GU, A); gemm(A, down_w, {}, Y)
rmsnorm_residual(x = Y, residual = R, final_norm, eps, out = X)
embedding(logits_indices, X, G)            // F32 row gather
gemm(G, tie ? embed : lm_head, {}, logits_out)
```

### 3.11 `tokenizer.h`

```cpp
class Tokenizer {                          // pimpl; move-only; const methods thread-safe
 public:
  static Result<Tokenizer> from_file(const std::filesystem::path& tokenizer_json);
  static Result<Tokenizer> from_json_string(std::string_view json);
  Result<std::vector<int32_t>> encode(std::string_view text, bool add_special_tokens) const; // invalid UTF-8 → kInvalidArgument
  Result<std::string> decode(std::span<const int32_t> ids, bool skip_special_tokens) const; // unknown id → kOutOfRange
  int32_t vocab_size() const noexcept;     // max id + 1 over vocab ∪ added
  std::optional<int32_t> token_to_id(std::string_view token) const;
  Result<std::string> id_to_token(int32_t id) const;
  bool is_special(int32_t id) const noexcept;
  ~Tokenizer(); Tokenizer(Tokenizer&&) noexcept; Tokenizer& operator=(Tokenizer&&) noexcept;
 private:
  struct Impl; std::unique_ptr<Impl> impl_;
};
class StreamDecoder {
 public:
  StreamDecoder(const Tokenizer& tok, bool skip_special_tokens);
  Result<std::string> push(int32_t id);   // emits lossy text for all bytes except a trailing
                                          // incomplete-but-still-valid UTF-8 prefix (≤3 bytes)
  std::string flush();                    // lossy-convert remainder
};
```

**允许的 `tokenizer.json` 结构**（白名单。不在白名单里的字段返回 `kUnimplemented`，消息里带 JSON 路径）：
- `normalizer`：`null` 或 `{"type":"NFC"}`。NFC 用 `utf8proc_map(..., UTF8PROC_STABLE|UTF8PROC_COMPOSE)`，结果用 `free()` 释放。
- `pre_tokenizer`：`Sequence[Split{pattern.Regex ∈ {QWEN2, LLAMA3}, behavior:"Isolated", invert:false}, ByteLevel{add_prefix_space:false, use_regex:false}]`。忽略 `trim_offsets`。
  - QWEN2（Qwen2.5 与 Qwen3 相同）：`(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
  - LLAMA3：与上面相同，只是把 `\p{N}` 换成 `\p{N}{1,3}`。
  - 按**完整字符串**精确匹配。匹配 QWEN2 时 `max_digits=1`，LLAMA3 时 `max_digits=3`。
- `model`：
  - `type:"BPE"`、`dropout:null`、`byte_fallback:false`、`unk_token:null`。
  - `continuing_subword_prefix` 和 `end_of_word_suffix` 为 null 或 `""`（Qwen 写的是 `""`，Llama 写的是 null）。
  - `ignore_merges` 默认 false（Llama-3.2 为 **true**；Qwen2.5 没有这个键）。
  - `merges` 有两种形式：`"a b"` 字符串（Qwen2.5）或 `["a","b"]` 数组（Qwen3、Llama-3.2）。字符串必须恰好按一个空格拆成两部分，否则 `kDataLoss`。
  - a、b、a+b 都必须在 vocab 里，否则 `kDataLoss`。
  - 256 个字节对应的字符都必须在 vocab 里，否则 `kUnimplemented`。
- `added_tokens`：每一项的 `normalized`、`lstrip`、`rstrip`、`single_word` 都必须为 false（三个参考文件均满足）。
- `post_processor`：`null` | `ByteLevel`（对 id 无影响）| `TemplateProcessing`（只处理 `single` 模板：`SpecialToken`→取 `special_tokens[id].ids`，`Sequence A`→文本 id）| 由以上组成的 `Sequence`。Llama-3.2 在 `add_special_tokens` 时会在开头加 `<|begin_of_text|>`。
- `decoder`：`ByteLevel`。

**编码流程（与 HF `tokenizers` 一致）：**
1. 校验 UTF-8，规则同 Rust：不允许过长编码、代理区码点、超过 U+10FFFF 的码点。
2. 在**原始文本**上切出 added token（不管 special 与否，都和 HF 一样始终切分）。用按字节构建的 trie 做**最左最长**匹配。
3. 对每个非 added 的片段：如果配置了 NFC 就先做 NFC → 预分词（见下面的状态机）→ 每一块做字节映射（GPT-2 `bytes_to_unicode`：33..126、161..172、174..255 映射到自身，其余 68 个字节按顺序映射到 256+n）→ BPE。
4. 如果 `add_special_tokens`，再执行 post-processor。

**预分词状态机**（`cps` 是码点序列。`L` 指 utf8proc 类别 Lu/Ll/Lt/Lm/Lo；`N` 指 Nd/Nl/No；`WS` 指 {0009–000D, 0020, 0085, 00A0, 1680, 2000–200A, 2028, 2029, 202F, 205F, 3000}；`OTHER` 指既不是 WS、也不是 L、也不是 N 的字符）：

```
while i < n:
  c = cps[i]
  R1 if c=='\'' : a=fold(cps[i+1]) ∈ {s,t,m,d} → emit[i,i+2); (a,fold(cps[i+2])) ∈ {re,ve,ll} → emit[i,i+3)
        fold = ASCII lowercase, plus U+017F→'s' (verify via golden corpus "'ſ"; drop rule if HF disagrees)
  R2 if L(c): emit maximal L-run from i
     if !L(c)&&!N(c)&&c∉{\r,\n} && L(cps[i+1]): emit c + maximal L-run from i+1
  R3 if N(c): emit up to max_digits consecutive N
  R4 k = (c==' ') ? i+1 : i; if OTHER(cps[k]): j = end of OTHER-run from k, then extend over [\r\n]*; emit[i,j)
  (now c ∈ WS) j = end of maximal WS-run from i
  R5 if any \r|\n in [i,j): emit [i, last_newline+1)
  R6 elif j==n: emit [i,j)   elif j-i>=2: emit [i,j-1)
  R7 else emit [i,j)
```

**BPE（与 HF `word.rs` 的 merge_all 一致）：**
- 如果 `ignore_merges` 为真，且整个块就在 vocab 里，直接输出这一个 id。
- 否则初始符号是每个已映射字符的 id，用双向链表保存。用最小堆存 `(rank, pos)`，平局时**位置小的先合并**。
- 每次弹出后，如果该位置已被删除，或 `(sym, next)` 现在对应的合并已经不是这一条（惰性失效），就跳过。
- 合并后，把新符号与前一个、后一个组成的配对压入堆。
- 合并表：`unordered_map<uint64_t((a<<32)|b), {rank, new_id}>`。

**解码：**
1. 把每个 id 换成字符串（vocab 中的字符串，或 added token 的原文）；如果 `skip_special_tokens` 就跳过 special token。
2. **对全部字符串**（包括 added token 的原文，与 HF `tokenizers` `ByteLevel` 解码器一致）按码点尝试字节反映射；只要该 token 中存在任意一个不在映射表里的码点，就回滚该 token 已追加的字节并原样输出该 token 的原始 UTF-8 字节。
3. 最后用 Rust `from_utf8_lossy` 的规则（"maximal subpart" 替换为 U+FFFD）转成文本。例如 `F0 9F 98` 变成一个 U+FFFD，`E0 80` 变成两个 U+FFFD。

### 3.12 `synthetic.h`、`runtime/generator.h`、`cuda_probe.h`

```cpp
// synthetic.h
enum class TinyArch : uint8_t { kLlama, kQwen2, kQwen3 };
struct TinyModelOptions { TinyArch arch = TinyArch::kQwen2; DType weight_dtype = DType::kF32;
                          uint64_t seed = 0x1915; bool sharded = false; };
// Writes config.json, model.safetensors (or 2 shards + model.safetensors.index.json), tokenizer.json.
Status write_tiny_model(const std::filesystem::path& dir, const TinyModelOptions& opts);
// Dims: H=64 Hq=4 Hkv=2 D=16 (qwen3: D=32) I=96 layers=2 V=320 max_pos=256 eps=1e-6.
//  llama: rope llama3 {factor 8, low 1, high 4, orig 32}, theta 10000, tie=false
//  qwen2: qkv_bias, theta 1e6, tie=true (no lm_head tensor written)
//  qwen3: qk_norm, head_dim 32, tie=false
// Weights: splitmix64-seeded uniform; linear ±0.15, embed ±0.5, norm 1±0.1, bias ±0.1.
// Tokenizer: 256 byte tokens (id = byte), ≥16 merges (ids 256..), QWEN2 pattern, normalizer null,
//            added special "<|endoftext|>" id 319 = eos_token_id.

// generator.h
struct GenerationOptions { int32_t max_new_tokens = 32; SamplingParams sampling;
                           bool stop_on_eos = true; std::vector<int32_t> extra_stop_ids; };
struct GenerationResult { std::vector<int32_t> output_ids; std::string finish_reason;  // "eos"|"length"|"max_seq_len"
                          int32_t prompt_tokens = 0; double prefill_ms = 0, decode_ms = 0; };
class Generator {                       // single-sequence offline generation
 public:
  static Result<Generator> create(CausalLM& model, Backend& backend, int32_t block_size = 16,
                                  Allocator& alloc = CpuAllocator::global());
  // KV: ceil(limits.max_seq_len/block_size) blocks; Arena(model.arena_bytes()); logits [1,V]; sample ws.
  Result<GenerationResult> generate(std::span<const int32_t> prompt_ids, const GenerationOptions& opts,
                                    const std::function<void(int32_t)>& on_token = {});
  // Prefill in chunks of limits.max_num_tokens (logits only for the last prompt token);
  // decode T=1; sampling step = number of tokens generated so far; blocks freed at end.
};

// cuda_probe.h (IGNIS_ENABLE_CUDA only)
struct CudaProbeInfo { std::string name; int cc_major = 0, cc_minor = 0; size_t total_mem = 0;
                       int driver_version = 0, runtime_version = 0; };
Result<CudaProbeInfo> cuda_probe(int device = 0);  // runs 1M-float vector add, checks result; ~10 MB, < 1 s
```

---

## 4. CLI：`apps/ignis_cli`

```
ignis_cli (--model DIR | --synthetic {llama|qwen2|qwen3} [--synthetic-dir DIR])
          (--prompt TEXT | --prompt-ids 1,2,3)
          [--max-new-tokens 32] [--temperature 0] [--top-k 0] [--top-p 1] [--seed 0]
          [--max-seq-len 2048] [--max-num-tokens 512] [--block-size 16]
          [--add-special-tokens 1] [--print-ids] [--log-level info]
```

- `args.h`：`struct CliOptions {…}; Result<CliOptions> parse_args(std::span<const std::string_view> argv);` 手写解析，不引入依赖。未知参数、两个互斥参数同时出现或都没给、数值不合法 → `kInvalidArgument`，打印用法后**退出码为 2**。
- `--synthetic` 会写到 `mkdtemp("/tmp/ignis-synth-XXXXXX")`，退出时 `remove_all`；如果给了 `--synthetic-dir` 就写到那里并保留。之后走的加载流程与真实模型**完全相同**。
- 生成的文本通过 `StreamDecoder` 逐 token 输出到 stdout，每个 token 后 flush。
- stderr 的最后一行固定是：`prompt_tokens=N new_tokens=M finish=<reason> prefill_ms=X decode_tok_s=Y`。
- 运行时出错时把 `Status::to_string()` 写到 stderr，**退出码为 1**。

---

## 5. Python golden 工具（在 H100 上运行，只用 CPU）

`python/requirements-golden.txt`：

```
# Golden generation only (H100 host). torch comes from the existing py310 env (2.6.0+cu124); do NOT reinstall.
transformers>=4.51,<5
tokenizers>=0.21,<1
safetensors>=0.4.3
numpy
```

**Python 环境：** 不要改动 py310 环境。如果缺包，执行 `python -m venv --system-site-packages /workdir/ignis-venvs/golden` 后再 `pip install -r`。实际版本号写进 manifest。

**运行方式：** `cd python && $PY -m ignis_tools.gen_golden <subcmd> --out /workdir/ignis-golden/...`。所有子命令都设置 `torch.manual_seed(1234)`、`torch.set_num_threads(16)`、`torch.use_deterministic_algorithms(True)`，并用 `local_files_only=True`。

| 子命令 | 输出 | 内容 |
|---|---|---|
| `dtype` | `dtype/dtype_golden.safetensors` | `f32_inputs` F32 [N]，包含 ±0、±inf、NaN、最大/最小正规数、f16 和 bf16 的次正规数、两种格式的 RNE 中点（正好在两个可表示值中间）、`randn*10^k`（k∈[-8,8]）共 2e5 个；`to_bf16` BF16 是 `x.bfloat16()` 的结果；`to_f16` F16 是 `x.half()` 的结果；`bf16_all_as_f32` 和 `f16_all_as_f32` 是全部 65536 种比特模式扩成 F32 的结果 |
| `tokenizer --tokenizer-json P --name N` | `tokenizer/N.jsonl` | 第一行：`{"meta":{tokenizer_json, sha256, tokenizers_version}}`。之后每行：`{"text", "add_special_tokens", "ids", "decoded"}`，其中 `decoded = tok.decode(ids, skip_special_tokens=False)`，另附 `decoded_skip`。语料 = `tokenizer_corpus.CASES` + `fuzz_cases(seed=7, n=1000)`。fuzz 只用 Python 3.10 `unicodedata` 中类别不为 Cn/Cs 的码点（即 Unicode 13 已分配的字符），避开 Unicode 版本差异。每条文本分别以 `add_special_tokens` = True / False 各跑一遍 |
| `tiny` | `tiny/{llama,qwen2,qwen3}{,-bf16}/` | 用 `{Llama,Qwen2,Qwen3}Config` 搭配和 C++ tiny 模型相同的维度（但 V=512），`attn_implementation="eager"`。重新初始化：线性层 U(±0.15)，embed U(±0.5)，norm 1+U(±0.1)，**bias U(±0.1)**（HF 默认 bias 初始化为 0，测不到 bias）。用 `save_pretrained(safe_serialization=True)` 保存。bf16 版本先把权重舍入成 bf16 再保存，golden 用舍入后的权重算。`golden.safetensors` 包含 `input_ids` I32 [40]（随机）、`logits` F32 [40,512]（来自 `model.double()`）、`inv_freq` F32（取 `model.model.rotary_emb.inv_freq.float()`）。另有 `meta.json` |
| `model --model-dir D --name qwen2.5-0.5b` | `real/<name>/golden.safetensors` + `meta.json` | 用 float64 加载（`torch_dtype=torch.float64`, eager）。三个 prompt：P0 `"The capital of France is"`；P1 `"人工智能的发展历程可以分为以下几个阶段："`；P2 `"def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"`。先用 HF 分词器编码（add_special_tokens=True），截到 ≤32 个 token；然后**每步对完整序列重新前向（不用 cache）**贪心生成 8 个 token。保存 `p{k}.input_ids`（prompt+生成部分）、`p{k}.prompt_len`、`p{k}.logits` F32 [S,V]（fp64 结果）。同时跑一遍 fp32 前向，把 `noise_floor_fp32_vs_fp64` 记进 meta。meta 还记录 `model_dir`、config.json 的 sha256 和各库版本 |

**为什么 golden 用 fp64：** 拿 fp32 的 HF 当参考，它自身的累加误差就可能接近 1e-3。改用 fp64 当参考，验收阈值 `max_abs ≤ 1e-3` 衡量的才是我们实现的误差。注意 HF 在 fp64 模型里，RMSNorm、softmax 和 RoPE 表仍按 fp32 计算（来自 transformers 源码；gen_golden 会记录 transformers 版本）。这些环节带来的误差在 1e-7 量级，比阈值小得多。

`tokenizer_corpus.CASES`（至少 60 条），必须覆盖：
- 英文缩写和大小写变体：`I'm`、`DON'T`、`'S`、`'ſ`
- 多空格、行尾空格、`\t`、`\r\n`、`\n\n\n`、只含空白的文本
- 数字：`12345`、`3.14159`、`１２３`（全角数字）、`٣٤٥`
- 中、日、韩文，表情符号和 ZWJ 序列，组合字符（`e\u0301`，用于测 NFC），以及 `\u00a0`、`\u3000`、`\u200b`、`\u2028`、`\u0085`
- 代码片段；特殊 token 嵌在文本里（`<|im_start|>user\nhi<|im_end|>`、`<|endoftext|>`；Llama 的 `<|begin_of_text|>`）
- 前缀重叠的 added token；空字符串；一条约 5000 字符、没有空格的长串

**模型和分词器文件：** 先在服务器上找已有副本（例如 `find /workdir /workdir1 -maxdepth 6 -name config.json -path '*Qwen2.5-0.5B*'`），找不到再下载到 `/workdir/models/`。

| 内容 | 是否必需 |
|---|---|
| Qwen2.5-0.5B 分词器 + 权重 | 必需 |
| Qwen3-0.6B 分词器 | 必需 |
| Qwen3-0.6B 权重的 golden | 可选，属于延伸目标 |
| Llama-3 分词器（`unsloth/Llama-3.2-1B` 的 tokenizer.json，Llama 许可） | 本地有就测；没有则 SKIP，并在报告里说明 |

**`/workdir/ignis-golden/manifest.json`** 列出所有已生成的条目和版本信息。C++ 测试通过 `IGNIS_GOLDEN_DIR` 找到它。

---

## 6. 测试计划（全部在 H100 上执行）

`tests/support/test_env.h` 提供：
- `golden_dir()`
- `golden_required()`：`IGNIS_REQUIRE_GOLDEN=1` 时为真
- `IGNIS_GOLDEN_OR_SKIP(relpath)`：文件缺失时，如果要求 golden 则 `FAIL()`，否则 `GTEST_SKIP()`
- `ScopedTempDir`：在 `testing::TempDir()` 下用 mkdtemp 创建，析构时删除
- `max_abs_diff`、`argmax`、`load_golden(path)`

用到 death test 的测试文件要设置 `GTEST_FLAG_SET(death_test_style, "threadsafe")`。

| 可执行文件（标签） | 必须覆盖的用例 |
|---|---|
| `ignis_test_core` (unit) | Status 的错误码、消息、`with_context`；Result 的取值、出错、只能移动的类型；两个宏能正确传递错误；`IGNIS_CHECK` 的 death test。**BF16/F16 全部 65536 种比特模式往返**（NaN 只要求仍是 NaN）；固定值用例：`f16(65504)=0x7BFF`，`65520→0x7C00`，`2^-24→0x0001`，`2^-25→0x0000`，`1.5·2^-24→0x0002`，`-0→0x8000`；`bf16(0x3F808000)=0x3F80`，`0x3F818000→0x3F82`，`0x7F7FFFFF→0x7F80`，NaN→0x7FC0。Shape 的溢出和负数维度；TensorView 的对齐、slice、select、reshape 后的 stride；`data_as` 类型不符时 death。CpuAllocator 的对齐（64、4096）和统计；Buffer 的移动语义；Arena 的 OOM 错误码、mark/reset、high_water、ArenaScope；**ASan 下 reset 后读取的 death test**（只在定义了 `__SANITIZE_ADDRESS__` 时编译）。日志级别解析和输出格式（`CaptureStderr`） |
| `ignis_test_loader` (unit) | Writer→Reader 往返：所有 dtype，包括零元素张量和形状为 `[]` 的张量；头部填充到 8 字节对齐；metadata 正确；`view().data()` 落在映射区内（证明零拷贝）。格式错误时返回 `kDataLoss`：截断、头部长度超出文件、头部 >100MB、JSON 损坏、重叠、空洞、越界、大小不符、负维度、未知 dtype（kInvalidArgument）、F8（kUnimplemented）。手工构造 misaligned 文件 → `view` 返回 kFailedPrecondition，`WeightStore` 复制后数值一致。分片：两个 shard 的 index 能正确解析；shard 缺失→kNotFound；张量名不在 shard 里→kDataLoss；`../x`→kInvalidArgument。ModelConfig：§3.8 表中的每条规则一个用例，并对三个真实 config 的内容（以原始字符串嵌入）断言 Qwen2.5（q 宽 896、kv=2、tie、bias）、Qwen3（head_dim 128≠64、qk_norm、eos 151645）、Llama-3.2（llama3 rope、factor 32、theta 5e5、tie） |
| `ignis_test_backend` (unit) | 每个算子都与 `reference_ops` 的朴素 fp64 实现比较（随机种子），权重 dtype 分别测 F32/BF16/F16。gemm 写到行步长 slice 上；embedding id 越界；rmsnorm 在有/无 residual、`out==x` 时都正确；不允许的别名→kInvalidArgument。rope_kv：与公式对照，测 qk_norm、slot=-1、pos 越界。**attention**：拿分页实现和连续存放 KV 的参考实现比较，B=3 个序列，(ctx,q_len) 为 (0,5)、(17,1)、(30,9)，BS=4，block table 打乱顺序；分别测 Hq/Hkv=4/2、4/4、4/1；positions 或 slot 与 block table 不一致→kInvalidArgument。sample：greedy 平局取最小下标；top_k=1 等于 greedy；相同 seed 和 step 结果相同；temp=1 时在 V=8 上抽 2 万次，分布误差 <0.02；top_p 保留最短前缀；NaN→kDataLoss。PagedKvCache：LIFO 顺序、耗尽、重复释放、视图形状、debug 模式下填充 NaN |
| `ignis_test_tokenizer` (unit) | 预分词按表驱动（`max_digits=1` 时期望结果都写出来了）：`"Hello world"`→`["Hello"," world"]`；`"I'm here"`→`["I","'m"," here"]`；`"  hello"`→`[" "," hello"]`；`"x  \n  y"`→`["x","  \n"," "," y"]`；`"a\r\nb"`→`["a","\r\n","b"]`；`"a  "`→`["a","  "]`；`"hello!!!\n"`→`["hello","!!!\n"]`；`"don't"`→`["don","'t"]`；`"'S"`→`["'S"]`；`"你好世界"`→`["你好世界"]`；`" 🙂🙂x"`→`[" 🙂🙂","x"]`；`"\tfoo"`→`["\tfoo"]`；`" 123"`→`[" ","1","2","3"]`；`"12345"`→ Qwen 为 `1,2,3,4,5`，Llama3 为 `123,45`。用代码内构造的小 tokenizer.json 测：合并顺序、平局取左、`ignore_merges`、最长 added token 优先（`<a>` 与 `<ab>`）、先切 added token 再做 NFC、256 个字节全部往返、lossy 解码示例、StreamDecoder 在多字节字符被拆到两个 id 时的行为、非法 UTF-8→kInvalidArgument、不支持的字段→kUnimplemented |
| `ignis_test_models` (unit) | 对 3 种架构 × {F32, BF16} × {单文件, 分片}（C++ 合成模型）：能加载；缺张量→kNotFound；形状不对→kInvalidArgument。以下性质要求**逐位相等**（CPU 参考实现每个输出元素的计算都与 batch 无关）：同一输入跑两次 forward；一次性 prefill 与 prefill(k) 后逐 token decode 在每个位置的 logits；分块 prefill 与完整 prefill；两条序列放在一个 batch 与分开跑；KV block 换一种排列（全部分配后按打乱顺序释放）。另外：`high_water ≤ arena_bytes()`，forward 返回后 `used()` 回到进入时的值；超限→对应错误码 |
| `ignis_test_noalloc` (unit) | 替换全部全局 `operator new/delete`（普通、数组、对齐、nothrow 版本），底层统一用 `malloc`/`posix_memalign` 加 `free`，计数器由一个 flag 控制。对每种 tiny 架构：prefill(T=7) 和 decode(T=1) 的 forward 期间，**分配次数必须为 0** |
| `ignis_test_runtime` / `ignis_test_cli_args` (unit) | Generator 的贪心结果，与手写"每步全量 forward 取 argmax"的循环结果一致；`max_new_tokens`/eos/max_seq_len 三种结束原因；prompt 长于 max_num_tokens 时走分块 prefill；采样在固定 seed 下可复现。参数解析：每类错误一个用例 |
| `ignis_test_golden` (golden) | dtype：与 torch 结果逐位相等（NaN 只要求是 NaN）。tokenizer：对 Qwen2.5 和 Qwen3（以及有 Llama-3.2 时）的每个 jsonl 文件，`encode` 和 `decode`/`decode_skip` **100% 一致**；失败时打印第一个不一致的样本（转义后的文本和两边 id 的差异）。tiny HF：6 个变体，`inv_freq` 误差 ≤1 ulp；每个位置的 logits `max_abs ≤ 1e-4`，top-1 100% 一致；完整 prefill 路径和 prefill(13)+逐 token decode 路径都要测（KV 跨越 block 边界，BS=16，长度 40） |
| `ignis_test_golden_real` (slow) | Qwen2.5-0.5B（bf16 权重，计算用 fp32+fp64 累加）：(a) P0–P2 完整 forward，所有位置 logits **`max_abs ≤ 1e-3`，top-1 100%**；(b) P0 走 prefill(prompt_len)+逐 token decode 路径，满足同样阈值；(c) P1 用 Generator 贪心生成 8 个 token，结果 == golden；(d) 我们对每个 prompt 文本 `encode` 的结果 == golden 的 prompt id。如果 top-1 失败，同时报告该位置 golden 的 top1−top2 差值 |
| `ignis_test_cuda` (cuda) | `cuda_probe(0)`：cc_major ≥ 8，向量加结果正确；打印设备名、驱动和运行时版本 |
| smoke / lint | 三种 synthetic 架构各跑一次 CLI；`check_forbidden_features.sh`（对 §0 列出的禁用项做 grep，另外检查 src/include 里没有 `throw`、src 里没有 `std::cout`/`printf`（logging.cpp 例外）） |

---

## 7. 脚本

- **`scripts/sync_h100.sh`（在 Mac 上运行）**：
  ```
  rsync -az --delete --exclude='/build/' --exclude='/.git/' --exclude='/.cache/' --exclude='__pycache__/' --exclude='.DS_Store' -e 'ssh -p 16534 -o ConnectTimeout=15 -o ServerAliveInterval=15' ./ h100:/workdir/ignis-infer/
  ```
  - 先检查当前目录下存在 `CMakePresets.json`，确认是在仓库根目录。
  - **只尝试一次，失败不重试。** 有记录显示，SSH 重试风暴会把 sshd 锁死。
  - 目标路径写死；golden 数据放在仓库外，`--delete` 不会删到它。
- **`scripts/fetch_deps.sh [DIR=/workdir/ignis-deps]`**：下载三个压缩包，文件名分别为 `googletest-1.17.0.tar.gz`、`nlohmann-json-3.12.0.tar.xz`、`utf8proc-2.10.0.tar.gz`，用 `sha256sum -c` 校验，不一致就报错退出。如果 H100 访问不了 GitHub，就在 Mac 上运行，再用 scp 传过去。
- **`scripts/h100_preflight.sh`（只读，不安装也不修改任何东西；关键项缺失时退出码非 0）**：
  - 系统：`uname -r`、`/etc/centos-release`、`ldd --version`
  - 工具版本：`g++ --version`、`cmake --version`（要求 ≥3.25）、`ninja`、`ccache`、`nvcc --version`（要求 12.4）
  - `cat $(g++ -print-file-name=libstdc++.so)`，确认是链接脚本
  - 检测 `g++ -print-file-name=libasan.so` 和 `libubsan.so`：如果宿主机已安装 64 位运行时，则运行开启 `-fsanitize=address,undefined` 的 C++20 探针和 LSan 泄漏检测；若缺失（例如 CentOS 7 `devtoolset-11` 未装 64 位 sanitizer RPM），打印提示改用 `linux-cpu-debug-nosan`（ASan/UBSan/LSan 交由 Ubuntu CI 执行）并运行无插桩 C++20 `-pthread` 探针
  - `cat /proc/sys/vm/mmap_rnd_bits`：值为 32 时打印 `USE: setarch x86_64 -R`
  - 用 `env` 查看 FLAGS 相关变量
  - cgroup 限制：`/sys/fs/cgroup/memory.max` 或 `memory/memory.limit_in_bytes`，以及 `cpu.max`
  - `nproc`、`free -g`、`df -h /workdir`
  - `nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv`（只读，看有没有别人在用 GPU）
  - `$IGNIS_GOLDEN_PY -c "import torch, transformers, tokenizers, safetensors; print(versions)"`，其中 `IGNIS_GOLDEN_PY` 默认为 `/workdir1/root_conda/envs/py310/bin/python`，**路径需要核实**
  - 查找本地是否已有 Qwen2.5、Qwen3、Llama-3.2 的副本
- **`scripts/run_m0_acceptance.sh`**：按 §8 的步骤 2–6 执行，`set -euo pipefail`，最后打印 PASS/FAIL 汇总表。

---

## 8. H100 上的执行顺序与资源估算

| 步骤 | 命令 | 资源（推算值） | 如何停止 |
|---|---|---|---|
| 0 | 在 Mac 上执行 `scripts/sync_h100.sh` | — | — |
| 1 | `export PATH=/workdir1/root_conda/envs/ignis-cu124/bin:$PATH; bash scripts/h100_preflight.sh` | 可忽略 | — |
| 2 | `cmake --preset linux-cpu-debug-nosan && cmake --build --preset linux-cpu-debug-nosan && ctest --preset linux-cpu-debug-nosan`（H100 CentOS 7 `devtoolset-11` 未装 64 位 `libasan` 时使用此预设；完整 ASan/UBSan 在 Ubuntu GitHub Actions CI `linux-cpu-debug` 中运行） | 48 路编译，内存峰值约 30 GB；测试几分钟 | Ctrl-C |
| 3 | golden 生成：`dtype`、`tokenizer`×N、`tiny`、`model`（Qwen2.5-0.5B 在 CPU 上以 fp64 运行，16 线程） | 内存约 8 GB，几分钟，**不占用 GPU** | Ctrl-C |
| 4 | `cmake --preset linux-cpu-release && cmake --build --preset linux-cpu-release && ctest --preset m0-acceptance` | Qwen2.5 的 golden 测试是单线程朴素 CPU 实现，每个测试用例约 1–3 分钟，ctest 会并行；每个进程约 3 GB（权重 mmap 共享页缓存） | Ctrl-C |
| 5 | `cmake --preset cuda-sm90 && cmake --build --preset cuda-sm90 && ctest --preset cuda-sm90 -L cuda` | **GPU 占用 <1 秒、约 10 MB** | 自动结束 |
| 6 | `objdump -T build/linux-cpu-release/bin/ignis_cli \| grep -o 'GLIBC[XX]*_[0-9.]*' \| sort -uV`，以及用 CLI 对 synthetic 和 Qwen2.5-0.5B 各生成 16 个 token | 可忽略 | — |

**M0 完成标准：**
- Debug 构建 **0 警告**；ASan、UBSan、LSan 全部通过（或经批准使用 `-noleak`）。
- `m0-acceptance` 全部通过，**不允许出现 SKIP**（Llama-3 分词器除外，需在报告中注明）。
- Qwen2.5 满足 `max_abs ≤ 1e-3`，top-1 100%，贪心生成的 8 个 token 完全一致；分词器 golden 100% 一致。
- `cuda_probe` 通过。
- release 版 CLI 满足 GLIBCXX ≤ 3.4.19、GLIBC ≤ 2.17。
- lint 通过；no-alloc 测试通过。

**建议的实现顺序（Coder 照此一次写完）：** 构建系统 → core → loader → backend（含 KV 缓存）→ tokenizer → synthetic → llama_family → runtime → CLI → 测试 → Python 工具 → 脚本。在 Mac 上只能跑 `check_forbidden_features.sh` 和 `python -m py_compile`，不运行 CMake。

---

## 9. 给独立审查（GPT-6.2-Sol Reviewer）的重点：8 类问题

1. **数值语义与 HF 不一致**
   - RoPE 应是 rotate_half，配对为 (i, i+D/2)，而不是相邻两个交错配对；cos/sin 表按 fp32 计算；llama3 频率缩放的公式与边界条件（用 `<`/`>`，不是 `<=`）。
   - RMSNorm：eps 在 sqrt 里面，最后的乘法用 fp32。
   - Qwen2 有 q/k/v bias，o_proj 没有；Qwen3 先做 qk_norm（按头、在 D 维上）再做 RoPE。
   - `head_dim` 取自 config（Qwen3 的 128≠H/heads）；`scale = head_dim^-0.5`。
   - tie 时用 embed 作 lm_head；GQA 的 kv 头是 `h/(Hq/Hkv)`，不是 `h%Hkv`。
2. **分页 KV 与因果掩码**
   - `ctx+j` 是闭区间，注意差一错误；分清 `seq_lens` 和 q_len。
   - slot 的计算与 block table 越界检查；分块 prefill 时的 positions。
   - 必须先写 KV 再读；slot=-1 的处理。
   - 校验函数是否真的拒绝了不一致的元数据。
3. **内存安全与生命周期**
   - SafetensorsFile/WeightStore 被释放后 view 悬空（模型必须持有 `shared_ptr`）。
   - 移动后的 MappedFile 被重复 munmap；Arena reset 后旧 view 还在用。
   - 算子输出与输入别名的检查是否真的检查了字节区间重叠。
   - 零拷贝 view 未对齐；u64 偏移量和 `numel*size` 溢出；100MB 头部上限；shard 文件名的路径穿越。
4. **forward 中的隐藏分配与 arena 尺寸偏差**
   - forward 路径里的 `std::vector`、`std::string`、`std::function`、`str_cat`、提前构造的 Status 消息、热路径日志、`stable_sort`。
   - `arena_bytes()` 和实际分配是否用同一个 `ForwardPlan` 计算。
5. **分词器正确性**
   - R1–R7 的顺序和回溯（R5 取最后一个换行，R6 的 j-1）；`\s` 集合；L/N 类别；`max_digits`；缩写的大小写折叠。
   - added token 最左最长匹配且在 NFC **之前**；NFC 只作用于非 added 片段。
   - `ignore_merges`；合并平局（rank 优先，其次位置）；两种 merges 格式；`""` 与 null 的 prefix/suffix。
   - 字节映射表正确（188 个映射到自身 + 68 个移位）；解码时对 added token 原文也做字节反映射；lossy 替换规则；Llama 的 TemplateProcessing BOS。
6. **dtype 转换**
   - f16 次正规数、RNE 平局向偶数舍入、溢出到 inf 的阈值、NaN 处理。
   - bf16 舍入进位进入指数位后到 inf。
   - 用 `bit_cast` 而不是 `reinterpret_cast`；小端断言；kernel 内层循环里不能出现 dtype 分支。
7. **错误处理与输入校验**
   - 用户或文件数据绝不能触发 `IGNIS_CHECK`/abort；nlohmann 异常在边界处被接住。
   - config 的默认值和别名：`dtype` 与 `torch_dtype`、`rope_type` 与 `type`、kv_heads/head_dim 为 null、eos 是列表。
   - 不支持的特性（滑动窗口、yarn、mlp_bias、partial rotary、未知的分词器字段）返回 kUnimplemented，而不是悄悄算错。
8. **工具链与确定性**
   - 禁用头文件和 API（GCC 11、glibc 2.17）；没有 `-static-libstdc++`；链接了 `Threads::Threads`。
   - 警告只作用于自有目标；sanitizer 选项在编译和链接时一致；golden 和 death test 的 SKIP/FAIL 逻辑正确。
   - `-ffp-contract=off`、无 fast-math、无未初始化读取（调试时 KV 填 NaN 正是为了暴露这类问题）。
   - 采样的平局规则和 RNG 能完全复现。
