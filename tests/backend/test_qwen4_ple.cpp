#include "ignis/backend/cpu_ref_backend.h"
#include "ignis/backend/qwen4_ops.h"
#include "support/tiny_fixtures.h"

namespace ignis::test {
namespace {

TEST(Qwen4Ple, RawHistoryMasksOnlyAcrossPredecessorEos) {
  CpuRefBackend backend;
  auto& ops = *backend.qwen4_ops();
  constexpr int32_t eos = 9;
  const int32_t ids[] = {eos, 8, 2, eos, eos, 1, 8, 2};
  int32_t ctx[] = {eos, eos}, slot = 0;
  const int64_t m[] = {INT64_MAX / 10, 23, 19};
  const int64_t size[] = {5, 5}, offsets[] = {0, 5};
  f8e4m3_t q[10];
  for (uint8_t i = 0; i < 10; ++i) q[i].bits = 0x38 + i;
  const TensorView shards[] = {view(q, {5, 1}), view(q + 5, {5, 1})};
  int64_t rows[16];
  float emb[16];
  int32_t pos = 0;
  for (const auto count : {1, 1, 3, 1, 2}) {
    int32_t starts[] = {0, count}, lens[] = {pos + count};
    const AttentionMetadata meta{1, count, count, lens[0], view(starts, {2}), view(lens, {1}), {}, {}, {}};
    ASSERT_TRUE(ops.ple_embed(view(ids + pos, {count}), meta, view(&slot, {1}), view(ctx, {1, 2}),
        eos, view(m, {3}), view(size, {2}), view(offsets, {2}), {shards, 5, 10, 1, 0.013671875f},
        view(rows + 2 * pos, {count, 2}), view(emb + 2 * pos, {count, 2})).ok());
    pos += count;
  }
  for (int32_t i = 0; i < 8; ++i) {
    const auto a = i >= 1 ? ids[i - 1] : eos;
    const auto b = i >= 2 && a != eos ? ids[i - 2] : eos;
    const uint64_t mix = (uint64_t(ids[i]) * m[0]) ^ (uint64_t(a) * m[1]);
    EXPECT_EQ(rows[2 * i], static_cast<int64_t>(mix % 5));
    EXPECT_EQ(rows[2 * i + 1], 5 + static_cast<int64_t>((mix ^ (uint64_t(b) * m[2])) % 5));
    for (int32_t h = 0; h < 2; ++h) {
      const auto v = f8e4m3_bits_to_f32(q[rows[2 * i + h]].bits) * 0.013671875f;
      EXPECT_EQ(emb[2 * i + h], bf16_bits_to_f32(f32_to_bf16_bits(v)));
    }
  }
  EXPECT_EQ(ctx[0], ids[6]);
  EXPECT_EQ(ctx[1], ids[7]);
}

TEST(Qwen4Ple, ZeroSimilarityGateAndNormalizedConvInput) {
  CpuRefBackend backend({4});
  auto& ops = *backend.qwen4_ops();
  int32_t starts[] = {0, 1}, length = 1, slot = 0;
  const AttentionMetadata meta{1, 1, 1, 1, view(starts, {2}), view(&length, {1}), {}, {}, {}};
  float k[] = {0, 0}, x[] = {1, 3}, v = 4, norm[] = {0, 1}, work[6]{};
  float conv[] = {0, 0, 0, 1, 0, 0, 0, 1}, state[18]{};
  ASSERT_TRUE(ops.ple_gate_conv_add(view(k, {1, 2}), view(&v, {1, 1}), view(norm, {2}),
      view(norm, {2}), view(norm, {2}), view(conv, {2, 1, 4}), 3, 1e-6f, meta, view(&slot, {1}),
      view(state, {1, 9, 2}), view(work, {1, 6}), view(x, {1, 2})).ok());
  EXPECT_NEAR(state[0], 1.f, 1e-6f);
  EXPECT_NEAR(state[1], 2.f, 1e-6f);
  EXPECT_NEAR(x[0], 1 + 2 + 0.73105858f, 1e-6f);
  EXPECT_NEAR(x[1], 3 + 2 + 1.7615942f, 1e-6f);
}

TEST(Qwen4Ple, ModelRejectsOutOfRangeMultiplier) {
  ScopedTempDir dir;
  ASSERT_TRUE(write_tiny_qwen4_model(dir.path()).ok());
  const int64_t value = INT64_MAX;
  ASSERT_TRUE(overwrite_fixture_tensor(dir.path(), ".layer_multipliers", std::as_bytes(std::span(&value, 1))).ok());
  CpuRefBackend backend;
  const auto model = Qwen4Model::load_from_dir(dir.path(), backend, {16, 1, 16});
  ASSERT_EQ(model.status().code(), StatusCode::kDataLoss) << model.status();
  EXPECT_NE(model.status().message().find("out of range"), std::string::npos) << model.status();
}

}  // namespace
}  // namespace ignis::test
