#pragma once

#if defined(IGNIS_ENABLE_CUDA) && IGNIS_ENABLE_CUDA
#include <nvtx3/nvToolsExt.h>

namespace ignis::detail {

class NvtxRange {
 public:
  explicit NvtxRange(const char* name) noexcept { nvtxRangePushA(name); }
  ~NvtxRange() { nvtxRangePop(); }
  NvtxRange(const NvtxRange&) = delete;
  NvtxRange& operator=(const NvtxRange&) = delete;
};

}  // namespace ignis::detail

#define IGNIS_NVTX_CONCAT_IMPL(a, b) a##b
#define IGNIS_NVTX_CONCAT(a, b) IGNIS_NVTX_CONCAT_IMPL(a, b)
#define IGNIS_NVTX_RANGE(name) \
  [[maybe_unused]] const ::ignis::detail::NvtxRange IGNIS_NVTX_CONCAT(ignis_nvtx_range_, __LINE__){name}
#else
#define IGNIS_NVTX_RANGE(name) ((void)0)
#endif
