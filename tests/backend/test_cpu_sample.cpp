#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "ignis/backend/cpu_ref_backend.h"
#include "support/test_env.h"

namespace ignis::test {
namespace {

TEST(CpuSample, TiesTopKTopPDeterminismAndNaN) {
  CpuRefBackend backend;
  std::array<float, 8> logits{1, 4, 4, -2, 0, 1, 2, 1};
  std::array<int32_t, 8> ws{};
  int32_t output = -1;
  uint64_t step = 5;
  SamplingParams params;
  const auto run = [&] {
    return backend.sample(view(logits.data(), {1, 8}), {&params, 1}, {&step, 1},
                          view(ws.data(), {8}), view(&output, {1}));
  };
  ASSERT_TRUE(run().ok());
  EXPECT_EQ(output, 1);
  params.temperature = 1;
  params.top_k = 1;
  ASSERT_TRUE(run().ok());
  EXPECT_EQ(output, 1);
  params.top_k = 0;
  params.top_p = 0.1f;
  ASSERT_TRUE(run().ok());
  EXPECT_EQ(output, 1);
  params.top_p = 0.6f;
  params.seed = 31;
  bool sampled[2]{};
  for (step = 0; step < 50; ++step) {
    ASSERT_TRUE(run().ok());
    const auto first = output;
    ASSERT_TRUE(run().ok());
    EXPECT_EQ(output, first);
    ASSERT_TRUE(output == 1 || output == 2);
    sampled[output - 1] = true;
  }
  EXPECT_TRUE(sampled[0] && sampled[1]);
  logits[0] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_EQ(run().code(), StatusCode::kDataLoss);
  logits[0] = 3;
  params.top_p = 0;
  EXPECT_EQ(run().code(), StatusCode::kInvalidArgument);
}

TEST(CpuSample, EmpiricalDistribution) {
  CpuRefBackend backend;
  constexpr int64_t vocab = 8, n = 20'000;
  constexpr std::array<float, vocab> row{-1, -0.25f, 0, 0.25f, 0.5f, 0.75f, 1, 1.5f};
  std::vector<float> logits(n * vocab);
  for (int64_t i = 0; i < n; ++i) std::copy(row.begin(), row.end(), logits.begin() + i * vocab);
  std::vector<SamplingParams> params(n, {1, 0, 1, 9185});
  std::vector<uint64_t> steps(n);
  std::iota(steps.begin(), steps.end(), uint64_t{0});
  std::vector<int32_t> out(n);
  std::array<int32_t, vocab> ws{}, counts{};
  ASSERT_EQ(backend.sample_workspace_bytes(n, vocab), vocab * sizeof(int32_t));
  ASSERT_TRUE(backend.sample(view(logits.data(), {n, vocab}), params, steps, view(ws.data(), {vocab}),
                              view(out.data(), {n})).ok());
  for (const auto id : out) {
    ASSERT_GE(id, 0);
    ASSERT_LT(id, vocab);
    ++counts[id];
  }
  const double sum = std::accumulate(row.begin(), row.end(), 0.0,
      [](double current, double value) { return current + std::exp(value); });
  for (int64_t i = 0; i < vocab; ++i) EXPECT_NEAR(double(counts[i]) / n, std::exp(row[i]) / sum, 0.02);
}

}  // namespace
}  // namespace ignis::test
