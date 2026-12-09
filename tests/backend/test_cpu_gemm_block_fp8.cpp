#include <cmath>
#include <cstring>

#include "ignis/backend/cpu_ref_backend.h"
#include "ignis/models/quant.h"
#include "support/test_env.h"

namespace ignis::test {
namespace {

TEST(CpuGemmBlockFp8, PartialAndTinyBlocksMatchDequantizedGemm) {
  CpuRefBackend one;
  CpuRefBackend four({4});
  for (const int64_t block : {16, 128}) {
    const int64_t n = block == 16 ? 32 : 200, k = block == 16 ? 48 : 300;
    const auto nr = (n + block - 1) / block, nc = (k + block - 1) / block;
    std::vector<f8e4m3_t> raw(n * k);
    std::vector<float> scale(nr * nc), dense(n * k), in(3 * k);
    for (int64_t i = 0; i < n * k; ++i) raw[i].bits = static_cast<uint8_t>((29 * i + 6) % 126);
    for (int64_t i = 0; i < nr * nc; ++i) scale[i] = std::ldexp(1.f, static_cast<int>(i) - 7);
    for (int64_t i = 0; i < 3 * k; ++i) in[i] = static_cast<float>((i * 11) % 37 - 18) / 17.f;
    const auto q = view(raw.data(), {n, k}), s = view(scale.data(), {nr, nc});
    const auto a = view(in.data(), {3, k});
    const auto w = view(dense.data(), {n, k});
    const auto b = static_cast<int32_t>(block);
    std::vector<float> reference(3 * n), serial(3 * n), parallel(3 * n);
    ASSERT_TRUE(dequantize_block_fp8_rows({q, s, b, b}, 0, n, w).ok());
    ASSERT_TRUE(one.gemm(a, w, {}, view(reference.data(), {3, n})).ok());
    ASSERT_TRUE(one.gemm_block_fp8(a, {q, s, b, b}, view(serial.data(), {3, n})).ok());
    ASSERT_TRUE(four.gemm_block_fp8(a, {q, s, b, b}, view(parallel.data(), {3, n})).ok());
    EXPECT_EQ(std::memcmp(reference.data(), serial.data(), reference.size() * sizeof(float)), 0);
    EXPECT_EQ(std::memcmp(serial.data(), parallel.data(), serial.size() * sizeof(float)), 0);
    scale.back() = 0;
    EXPECT_EQ(one.gemm_block_fp8(a, {q, s, b, b}, view(serial.data(), {3, n})).code(), StatusCode::kDataLoss);
  }
}

}  // namespace
}  // namespace ignis::test
