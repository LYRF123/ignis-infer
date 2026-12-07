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
ignis_check_flags()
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
