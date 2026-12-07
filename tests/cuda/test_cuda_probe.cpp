#include <iostream>

#include <gtest/gtest.h>

#include "ignis/backend/cuda_probe.h"
#include "ignis/core/nvtx.h"

namespace ignis {
namespace {

TEST(CudaProbe, VectorAddOnDeviceZero) {
  IGNIS_NVTX_RANGE("cuda_probe_test");
  const auto result = cuda_probe(0);
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_GE(result->cc_major, 8);
  std::cout << result->name << " CC " << result->cc_major << '.' << result->cc_minor
            << " driver=" << result->driver_version << " runtime=" << result->runtime_version << '\n';
}

}  // namespace
}  // namespace ignis
