#include <cmath>

#include "ignis/backend/cpu_ref_backend.h"
#include "ignis/backend/qwen4_ops.h"
#include "support/qwen4_reference_ops.h"
#include "support/test_env.h"

namespace ignis::test {
namespace {

TEST(Qwen4Hc, GroupedOnePlusNormAndMixer) {
  constexpr int64_t h = 64, n = 4, r = 16, w = n * h;
  float input[w], norm[w], down[r * w]{}, up[w * r]{}, inject[n * w]{};
  float work[2 * w + r], mixed[h], final[h], inj[n], f[h];
  for (int64_t i = 0; i < w; ++i) {
    input[i] = (i % 19 - 7) / 16.f;
    norm[i] = (i / h + 1) / 16.f;
    up[i * r] = static_cast<float>(i / h + 1);
  }
  down[0] = 2.0f;
  for (int64_t s = 0; s < n; ++s) inject[s * w + s * h] = 3.0f;
  std::fill_n(f, h, 0.25f);
  const auto normalized = reference_norm1p(input, norm, h, 1e-6f);
  const double low = normalized[0] * 2 / n;
  const auto active = static_cast<float>(low * reference_sigmoid(low));
  CpuRefBackend backend({4});
  auto& ops = *backend.qwen4_ops();
  const auto X = view(input, {1, w});
  const auto scratch = view(work, {1, 2 * w + r});
  ASSERT_TRUE(ops.hc_pre(X, view(norm, {w}), view(down, {r, w}), view(up, {w, r}),
      view(inject, {n, w}), 1e-6f, scratch, view(mixed, {1, h}), view(inj, {1, n})).ok());
  ASSERT_TRUE(ops.hc_pre(X, view(norm, {w}), view(down, {r, w}), view(up, {w, r}),
      {}, 1e-6f, scratch, view(final, {1, h}), {}).ok());
  for (int64_t i = 0; i < h; ++i) {
    double sum = 0;
    for (int64_t s = 0; s < n; ++s) {
      const float gate = static_cast<float>(reference_sigmoid(double(active) * (s + 1)));
      sum += double(gate) * normalized[s * h + i];
    }
    EXPECT_FLOAT_EQ(mixed[i], static_cast<float>(sum / n));
    EXPECT_EQ(mixed[i], final[i]);
  }
  const std::vector<float> original(input, input + w);
  ASSERT_TRUE(ops.hc_post(view(f, {1, h}), view(inj, {1, n}), X).ok());
  for (int64_t s = 0; s < n; ++s) {
    const float expect = static_cast<float>(2 * reference_sigmoid(float(3 * normalized[s * h]) / n));
    EXPECT_FLOAT_EQ(inj[s], expect);
    for (int64_t i = 0; i < h; ++i) EXPECT_FLOAT_EQ(input[s * h + i], original[s * h + i] + expect * f[i]);
  }
}

}  // namespace
}  // namespace ignis::test
