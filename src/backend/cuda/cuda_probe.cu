#include "ignis/backend/cuda_probe.h"

#include <cuda_runtime.h>

#include <vector>

namespace ignis {
namespace {
constexpr int kItems = 1 << 20;
constexpr int kThreads = 256;

__global__ void add(const float* x, float* y) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  y[i] += x[i];
}

struct DeviceBuffer {
  float* data = nullptr;
  ~DeviceBuffer() { if (data) (void)cudaFree(data); }
};

Status cuda_status(cudaError_t code, const char* operation) {
  return code == cudaSuccess ? Status() : internal_error(str_cat(operation, ": ", cudaGetErrorString(code)));
}
}  // namespace

Result<CudaProbeInfo> cuda_probe(int device) {
  int count = 0;
  IGNIS_RETURN_IF_ERROR(cuda_status(cudaGetDeviceCount(&count), "cudaGetDeviceCount"));
  if (device < 0 || device >= count) return out_of_range("CUDA device index");
  IGNIS_RETURN_IF_ERROR(cuda_status(cudaSetDevice(device), "cudaSetDevice"));
  cudaDeviceProp properties{};
  IGNIS_RETURN_IF_ERROR(cuda_status(cudaGetDeviceProperties(&properties, device), "CUDA properties"));
  CudaProbeInfo info{properties.name, properties.major, properties.minor, properties.totalGlobalMem};
  IGNIS_RETURN_IF_ERROR(cuda_status(cudaDriverGetVersion(&info.driver_version), "CUDA driver version"));
  IGNIS_RETURN_IF_ERROR(cuda_status(cudaRuntimeGetVersion(&info.runtime_version), "CUDA runtime version"));
  constexpr size_t bytes = size_t{kItems} * sizeof(float);
  DeviceBuffer x, y;
  IGNIS_RETURN_IF_ERROR(cuda_status(cudaMalloc(&x.data, bytes), "cudaMalloc x"));
  IGNIS_RETURN_IF_ERROR(cuda_status(cudaMalloc(&y.data, bytes), "cudaMalloc y"));
  std::vector<float> host(kItems);
  for (int i = 0; i < kItems; ++i) host[i] = static_cast<float>(i % 509);
  IGNIS_RETURN_IF_ERROR(cuda_status(cudaMemcpy(x.data, host.data(), bytes, cudaMemcpyHostToDevice), "copy x"));
  for (int i = 0; i < kItems; ++i) host[i] = static_cast<float>(i % 31);
  IGNIS_RETURN_IF_ERROR(cuda_status(cudaMemcpy(y.data, host.data(), bytes, cudaMemcpyHostToDevice), "copy y"));
  add<<<kItems / kThreads, kThreads>>>(x.data, y.data);
  IGNIS_RETURN_IF_ERROR(cuda_status(cudaGetLastError(), "vector add launch"));
  IGNIS_RETURN_IF_ERROR(cuda_status(cudaMemcpy(host.data(), y.data, bytes, cudaMemcpyDeviceToHost), "copy result"));
  for (int i = 0; i < kItems; ++i) {
    if (host[i] != static_cast<float>(i % 509 + i % 31)) return data_loss("CUDA vector add mismatch");
  }
  return info;
}

}  // namespace ignis
