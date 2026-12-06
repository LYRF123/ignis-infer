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
