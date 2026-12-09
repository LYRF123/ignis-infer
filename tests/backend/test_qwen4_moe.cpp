#include <cmath>

#include "ignis/backend/cpu_ref_backend.h"
#include "ignis/backend/qwen4_ops.h"
#include "ignis/core/buffer.h"
#include "support/qwen4_reference_ops.h"
#include "support/test_env.h"

namespace ignis::test {
namespace {

TEST(Qwen4Moe, RoutingTiesAndNormalization) {
  CpuRefBackend backend({4});
  auto& ops = *backend.qwen4_ops();
  const float scores[] = {0.f, 1.f, 1.f, 0.f, 2.f, 1.f, 0.f, 0.f};
  int32_t ids[4]{};
  float weights[4]{};
  for (const auto norm : {true, false}) {
    ASSERT_TRUE(ops.moe_route(view(scores, {2, 4}), 2, norm, view(ids, {2, 2}), view(weights, {2, 2})).ok());
    EXPECT_EQ((std::vector<int32_t>{ids, ids + 4}), (std::vector<int32_t>{1, 2, 0, 1}));
    EXPECT_FLOAT_EQ(weights[0], norm ? 0.5f : static_cast<float>(1 / (2 + 2 * std::exp(-1.0))));
    EXPECT_FLOAT_EQ(weights[0], weights[1]);
    EXPECT_FLOAT_EQ(weights[2], static_cast<float>(1 / (1 + std::exp(-1.0) + (norm ? 0 : 2 * std::exp(-2.0)))));
  }
}

TEST(Qwen4Moe, ExpertOrderGateUpAndSharedContribution) {
  CpuRefBackend backend;
  auto& ops = *backend.qwen4_ops();
  f8e4m3_t one{0x38}, two{0x40}, negative{0xb8}, zero{0};
  float unit = 1, huge = std::ldexp(1.f, 60);
  const auto weight = [&](f8e4m3_t& q, float& scale) {
    return Fp8BlockWeightView{view(&q, {1, 1}), view(&scale, {1, 1}), 1, 1};
  };
  const Fp8BlockWeightView gate[] = {weight(one, unit), weight(one, unit), weight(two, unit)};
  const Fp8BlockWeightView up[] = {weight(two, unit), weight(two, unit), weight(one, unit)};
  const Fp8BlockWeightView down[] = {weight(one, huge), weight(negative, huge), weight(one, unit)};
  const int32_t reversed[] = {2, 1, 0};
  const float weights[] = {1, 1, 1};
  float x = 1, shared = 4, shared_gate = 0, y = 0;
  auto work = Buffer::allocate(CpuAllocator::global(), ops.moe_workspace_bytes(1, 1, 1, 3, 3)).value();
  const auto scratch = work.view(DType::kU8, {static_cast<int64_t>(work.size())}).value();
  ASSERT_TRUE(ops.moe_experts_fp8(view(&x, {1, 1}), view(reversed, {1, 3}), view(weights, {1, 3}),
      gate, up, down, view(&shared, {1, 1}), view(&shared_gate, {1, 1}), scratch, view(&y, {1, 1})).ok());
  EXPECT_FLOAT_EQ(y, static_cast<float>(2 * reference_sigmoid(2) + 2));
  const Fp8BlockWeightView no_down[] = {weight(zero, unit)};
  const int32_t invalid = 1;
  EXPECT_EQ(ops.moe_experts_fp8(view(&x, {1, 1}), view(&invalid, {1, 1}), view(weights, {1, 1}),
      std::span(gate).first(1), std::span(up).first(1), no_down, view(&shared, {1, 1}),
      view(&shared_gate, {1, 1}), scratch, view(&y, {1, 1})).code(), StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace ignis::test
