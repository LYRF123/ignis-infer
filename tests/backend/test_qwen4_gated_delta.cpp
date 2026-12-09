#include <cmath>

#include "ignis/backend/cpu_ref_backend.h"
#include "ignis/backend/qwen4_ops.h"
#include "support/qwen4_reference_ops.h"
#include "support/test_env.h"

namespace ignis::test {
namespace {

TEST(Qwen4GatedDelta, ContiguousHeadReplicationAndTranspose) {
  constexpr int32_t nk = 2, nv = 4, dk = 2, dv = 3, length = 3;
  const float q[nk * dk] = {0.1f, 0.3f, 0.8f, -0.4f};
  const float k[nk * dk] = {0.9f, 0.3f, -0.1f, 0.5f};
  float queries[length * nk * dk], keys[length * nk * dk], values[length * nv * dv];
  float a[length * nv], b[length * nv], A_log[nv], dt_bias[nv], ss[nv * dk * dv];
  float output[length * nv * dv]{}, split[length * nv * dv]{}, z[length * nv * dv]{}, normed[length * nv * dv]{};
  for (int32_t t = 0; t < length; ++t) {
    std::copy_n(q, nk * dk, queries + t * nk * dk);
    std::copy_n(k, nk * dk, keys + t * nk * dk);
  }
  for (int32_t i = 0; i < length * nv * dv; ++i) values[i] = (i - 11) * 0.125f;
  for (int32_t i = 0; i < length * nv; ++i) {
    a[i] = (i % 2) ? 21.f : -2.75f;
    b[i] = (i - 5) * 0.25f;
  }
  for (int32_t i = 0; i < nv; ++i) {
    A_log[i] = -3.25f;
    dt_bias[i] = i * 0.125f;
  }
  for (int32_t i = 0; i < nv * dk * dv; ++i) ss[i] = (i - 5) * 0.0625f;
  std::vector<float> expected_state(ss, ss + nv * dk * dv), split_state = expected_state;
  int32_t slot = 0;
  CpuRefBackend backend({4});
  auto& ops = *backend.qwen4_ops();
  const auto dispatch = [&](int32_t pos, int32_t t, float* s, float* out) {
    int32_t starts[] = {0, t}, lens[] = {pos + t};
    const AttentionMetadata meta{1, t, t, lens[0], view(starts, {2}), view(lens, {1}), {}, {}, {}};
    return ops.gated_delta_rule(view(queries + pos * nk * dk, {t, nk, dk}),
        view(keys + pos * nk * dk, {t, nk, dk}), view(values + pos * nv * dv, {t, nv, dv}),
        view(b + pos * nv, {t, nv}), view(a + pos * nv, {t, nv}), view(A_log, {nv}), view(dt_bias, {nv}),
        meta, view(&slot, {1}), view(s, {1, nv, dk, dv}), view(out + pos * nv * dv, {t, nv, dv}));
  };
  ASSERT_TRUE(dispatch(0, length, ss, output).ok());
  for (int32_t t = 0; t < length; ++t) {
    ASSERT_TRUE(dispatch(t, 1, split_state.data(), split).ok());
    for (int32_t h = 0; h < nv; ++h) {
      const auto kh = h / 2;
      const auto normalize = [&](const float* v, double scale) {
        const double inv = scale / std::sqrt(double(v[0]) * v[0] + double(v[1]) * v[1] + 1e-6);
        return std::array<float, 2>{static_cast<float>(v[0] * inv), static_cast<float>(v[1] * inv)};
      };
      const auto query = normalize(q + kh * dk, 1 / std::sqrt(double(dk)));
      const auto key = normalize(k + kh * dk, 1);
      const auto offset = t * nv + h;
      const double dt = double(a[offset]) + dt_bias[h];
      const float decay = static_cast<float>(-std::exp(double(A_log[h])) * (dt > 20 ? dt : std::log1p(std::exp(dt))));
      const float beta = static_cast<float>(reference_sigmoid(b[offset]));
      const auto result = reference_delta_step(std::span(expected_state).subspan(h * dk * dv, dk * dv),
          query, key, {values + offset * dv, dv}, beta, decay);
      for (int32_t j = 0; j < dv; ++j) {
        EXPECT_EQ(output[offset * dv + j], split[offset * dv + j]);
        EXPECT_EQ(output[offset * dv + j], result[j]);
      }
    }
  }
  EXPECT_TRUE(std::equal(expected_state.begin(), expected_state.end(), ss));
  EXPECT_TRUE(std::equal(split_state.begin(), split_state.end(), ss));
  const float weight[] = {0.5f, 2.f, 0.f};
  ASSERT_TRUE(ops.gated_rmsnorm(view(output, {length, nv, dv}), view(z, {length, nv, dv}),
      view(weight, {dv}), 1e-6f, Qwen4GateAct::kSigmoid, view(normed, {length, nv, dv})).ok());
  for (int32_t head = 0; head < length * nv; ++head) {
    const auto* row = output + head * dv;
    double sum = 0;
    for (int32_t j = 0; j < dv; ++j) sum += double(row[j]) * row[j];
    for (int32_t j = 0; j < dv; ++j) {
      const float normalized = static_cast<float>(row[j] * (1 / std::sqrt(sum / dv + double(1e-6f))));
      EXPECT_EQ(normed[head * dv + j], static_cast<float>(double(normalized) * weight[j] * 0.5));
    }
  }
}

}  // namespace
}  // namespace ignis::test
