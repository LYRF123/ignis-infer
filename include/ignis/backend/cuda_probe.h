#pragma once

#include <cstddef>
#include "ignis/core/result.h"

namespace ignis {

struct CudaProbeInfo { std::string name; int cc_major = 0, cc_minor = 0; size_t total_mem = 0;
                       int driver_version = 0, runtime_version = 0; };
Result<CudaProbeInfo> cuda_probe(int device = 0);  // runs 1M-float vector add, checks result; ~10 MB, < 1 s

}  // namespace ignis
