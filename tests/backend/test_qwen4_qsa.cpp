#include <algorithm>
#include <cmath>

#include "ignis/backend/cpu_ref_backend.h"
#include "ignis/backend/qwen4_ops.h"
#include "support/qwen4_reference_ops.h"
#include "support/tiny_fixtures.h"

namespace ignis::test {
namespace {

TEST(Qwen4Qsa, DenseToSparseTieAndMissingSelf) {
  CpuRefBackend backend({4});
  auto& ops = *backend.qwen4_ops();
  constexpr int32_t t = 16, b = 8, g = 4, n = b + g - 1;
  int32_t ids[t]{}, blocks[] = {1, 0};
  SingleBatch batch(ids, 0, blocks, 8, {});
  float queries[t * 2 * 2]{}, index[2 * 2 * 2]{};
  int32_t sel[t * n]{}, count[t]{};
  auto work = Buffer::allocate(CpuAllocator::global(), ops.workspace_bytes(t, t)).value();
  const auto ws = work.view(DType::kU8, {static_cast<int64_t>(work.size())}).value();
  ASSERT_TRUE(ops.indexer_select(view(queries, {t, 2, 2}), view(index, {2, 2, 2}),
      batch.view().attn, b, g, ws,
      view(sel, {t, n}), view(count, {t})).ok());
  for (int32_t pos = 0; pos < t; ++pos) {
    const auto tail = (pos + 1) % g;
    const auto expected = pos < 11 ? pos + 1 : b + tail;
    EXPECT_EQ(count[pos], expected);
    for (int32_t i = 0; i < n; ++i) {
      int32_t value = -1;
      if (i < expected) value = (pos >= 11 && i >= b) ? pos + 1 - tail + i - b : i;
      EXPECT_EQ(sel[pos * n + i], value) << pos << ' ' << i;
    }
  }
  EXPECT_EQ(sel[11 * n + 7], 7);
  EXPECT_EQ(sel[11 * n + 8], -1);
}

TEST(Qwen4Qsa, GroupMeanThenNormAtGroupStartAcrossChunks) {
  CpuRefBackend backend;
  auto& ops = *backend.qwen4_ops();
  int32_t ids[4]{}, blocks[] = {0}, slot = 0;
  float iqk[] = {1, 2, 1, 0, 1, 2, 2, 0, 1, 2, 3, 0, 1, 2, 4, 0};
  float q_norm[2]{}, k_norm[] = {0, 1}, tail[4 * 2]{}, iq[8]{}, cache[2]{};
  float cos[] = {0, 1, 1, 1}, sin[] = {1, 0, 0, 0};
  const auto execute = [&](int32_t pos, int32_t n) {
    SingleBatch batch{std::span<const int32_t>(ids).subspan(pos, n), pos, blocks, 4, {}};
    return ops.indexer_prepare(view(iqk + pos * 4, {n, 4}), view(q_norm, {2}), view(k_norm, {2}),
        1e-6f, view(cos, {4, 1}), view(sin, {4, 1}), batch.view().attn, view(&slot, {1}),
        view(tail, {1, 4, 2}), view(iq + pos * 2, {n, 1, 2}), view(cache, {1, 1, 2}));
  };
  ASSERT_TRUE(execute(0, 3).ok());
  EXPECT_EQ(cache[1], 0.f);
  ASSERT_TRUE(execute(3, 1).ok());
  EXPECT_EQ(cache[0], 0.f);
  EXPECT_NEAR(cache[1], std::sqrt(2.f), 1e-6f);
  EXPECT_LT(iq[0], 0);
}

TEST(Qwen4Qsa, InterleavedQueryAndGatePartialRopeAndGqa) {
  CpuRefBackend backend({4});
  auto& ops = *backend.qwen4_ops();
  constexpr int64_t h = 4, kv = 2, d = 12, r = 8;
  float qg[h * 2 * d]{}, key[kv * d]{}, vals[kv * d], norm[d]{}, q[h * d]{}, kc[kv * d]{}, vc[kv * d]{};
  float cos[r / 2]{}, sin[r / 2]; std::fill_n(sin, r / 2, 1.f);
  for (int64_t head = 0; head < h; ++head) {
    for (int64_t i = 0; i < d; ++i) {
      qg[head * 2 * d + i] = static_cast<float>(head * 2 + i + 1);
      qg[head * 2 * d + d + i] = static_cast<float>(head);
    }
  }
  for (int64_t i = 0; i < kv * d; ++i) vals[i] = static_cast<float>(i + 1);
  int32_t token = 0, block = 0, selected = 0, count = 1;
  SingleBatch batch({&token, 1}, 0, {&block, 1}, 1, {});
  const auto meta = batch.view().attn;
  const auto queries = view(q, {1, h, d}), keys = view(kc, {1, 1, kv, d}), values = view(vc, {1, 1, kv, d});
  ASSERT_TRUE(ops.qsa_prepare(view(qg, {1, 2 * h * d}), view(key, {1, kv * d}), view(vals, {1, kv * d}),
      view(norm, {d}), view(norm, {d}), 1e-6f, view(cos, {1, r / 2}), view(sin, {1, r / 2}),
      meta, queries, keys, values).ok());
  const int64_t strides[] = {2 * h * d, 2 * d, 1};
  const auto gate = TensorView::make_strided(qg + d, DType::kF32, {1, h, d}, strides).value();
  auto scratch = Buffer::allocate(CpuAllocator::global(), ops.workspace_bytes(1, 1)).value();
  const auto ws = scratch.view(DType::kU8, {static_cast<int64_t>(scratch.size())}).value();
  float result[h * d]{};
  ASSERT_TRUE(ops.indexed_attention(queries, keys, values, meta, view(&selected, {1, 1}), view(&count, {1}),
      1.f, gate, ws, view(result, {1, h * d})).ok());
  for (int64_t head = 0; head < h; ++head) {
    const auto expected = reference_norm1p({qg + head * 2 * d, d}, norm, d, 1e-6f);
    for (int64_t i = 0; i < d; ++i) {
      const float rotated = i < r / 2 ? -expected[i + r / 2] : i < r ? expected[i - r / 2] : expected[i];
      EXPECT_EQ(q[head * d + i], rotated);
      EXPECT_FLOAT_EQ(result[head * d + i],
                      static_cast<float>(vals[(head / 2) * d + i] * reference_sigmoid(head)));
    }
  }
}

}  // namespace
}  // namespace ignis::test
