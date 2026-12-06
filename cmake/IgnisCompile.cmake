include_guard(GLOBAL)

function(ignis_check_flags)
  set(_flag_vars CMAKE_CXX_FLAGS CMAKE_C_FLAGS CMAKE_EXE_LINKER_FLAGS
      CMAKE_SHARED_LINKER_FLAGS CMAKE_MODULE_LINKER_FLAGS)
  if(IGNIS_ENABLE_CUDA)
    list(APPEND _flag_vars CMAKE_CUDA_FLAGS)
  endif()
  set(_config_vars "")
  set(_configs ${CMAKE_BUILD_TYPE} ${CMAKE_CONFIGURATION_TYPES})
  foreach(_config IN LISTS _configs)
    string(TOUPPER "${_config}" _upper_config)
    foreach(_base IN LISTS _flag_vars)
      list(APPEND _config_vars "${_base}_${_upper_config}")
    endforeach()
  endforeach()
  foreach(_v IN LISTS _flag_vars _config_vars)
    if("${${_v}}" MATCHES "static-libstdc\\+\\+|static-libgcc|ffast-math|Ofast")
      message(FATAL_ERROR "${_v} contains a forbidden flag: '${${_v}}' "
        "(devtoolset-11 already links libstdc++_nonshared.a statically; fast-math breaks determinism)")
    endif()
  endforeach()
endfunction()
ignis_check_flags()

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
