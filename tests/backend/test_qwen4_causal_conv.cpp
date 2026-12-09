#include "ignis/backend/cpu_ref_backend.h"
#include "ignis/backend/qwen4_ops.h"
#include "support/qwen4_reference_ops.h"
#include "support/test_env.h"

namespace ignis::test {
namespace {

TEST(Qwen4CausalConv, RingWrapAndChunking) {
  CpuRefBackend backend({4});
  auto& ops = *backend.qwen4_ops();
  constexpr int32_t length = 27;
  float input[length], full[length], chunked[length], w[] = {0.125f, -0.25f, 0.5f, 2.f};
  for (int32_t i = 0; i < length; ++i) input[i] = (i % 11 - 5) * 0.25f;
  for (const auto dilation : {1, 3}) {
    const auto depth = 3 * dilation;
    std::vector<float> ring(depth), reference(depth);
    int32_t slot = 0;
    const auto execute = [&](int32_t offset, int32_t count, float* out, float* history) {
      int32_t starts[] = {0, count}, lens[] = {offset + count};
      AttentionMetadata meta{1, count, count, offset + count, view(starts, {2}), view(lens, {1}), {}, {}, {}};
      return ops.causal_conv_silu(view(input + offset, {count, 1}), view(w, {1, 1, 4}), dilation,
          meta, view(&slot, {1}), view(history, {1, depth, 1}), view(out + offset, {count, 1}));
    };
    ASSERT_TRUE(execute(0, length, full, reference.data()).ok());
    int32_t done = 0;
    for (const int32_t n : {depth - 1, depth, length - 2 * depth + 1}) {
      ASSERT_TRUE(execute(done, n, chunked, ring.data()).ok());
      done += n;
    }
    EXPECT_EQ(ring, reference);
    for (int32_t i = 0; i < length; ++i) {
      EXPECT_EQ(full[i], chunked[i]);
      EXPECT_EQ(full[i], reference_causal_conv(input, w, i, dilation));
    }
  }
}

}  // namespace
}  // namespace ignis::test
