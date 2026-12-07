#include <algorithm>
#include <random>

#include "ignis/backend/cpu_ref_backend.h"
#include "support/reference_ops.h"
#include "support/test_env.h"

namespace ignis::test {
namespace {

TEST(CpuAttention, PagedMixedBatchMatchesContinuousReference) {
  constexpr int32_t queries = 15, hq = 4, dim = 4, bs = 4, blocks = 17, max_blocks = 10;
  int32_t starts[] = {0, 5, 6, 15};
  int32_t lens[] = {5, 18, 39};
  int32_t tables[3 * max_blocks]{};
  int32_t pos[queries]{}, slots[queries]{};
  auto table_view = view(tables, {3, max_blocks});
  const AttentionMetadata meta{3, queries, 9, 39, view(starts, {4}), view(lens, {3}),
      table_view, view(slots, {queries}), view(pos, {queries})};
  std::mt19937 rng(19);
  std::uniform_real_distribution<float> random(-1.0f, 1.0f);
  const int32_t order[] = {7, 12, 3, 8, 13, 11, 0, 15, 9, 14, 6, 5, 10, 1, 4, 2, 16};
  CpuRefBackend backend;
  std::vector<float> q(queries * hq * dim);
  for (auto& x : q) x = random(rng);
  const auto q_view = view(q.data(), {queries, hq, dim});
  for (const int32_t hkv : {2, 4, 1}) {
    std::vector<float> k(blocks * bs * hkv * dim), v(k.size()), out(q.size());
    std::vector<std::vector<float>> contiguous_k(3), contiguous_v(3);
    size_t page = 0;
    for (int seq = 0; seq < 3; ++seq) {
      for (int i = 0; i < (lens[seq] + bs - 1) / bs; ++i) tables[seq * max_blocks + i] = order[page++];
      for (int t = starts[seq]; t < starts[seq + 1]; ++t) {
        pos[t] = lens[seq] - (starts[seq + 1] - t);
        slots[t] = tables[seq * max_blocks + pos[t] / bs] * bs + pos[t] % bs;
      }
    }
    for (auto& x : k) x = random(rng);
    for (auto& x : v) x = random(rng);
    for (int seq = 0; seq < 3; ++seq) {
      for (int p = 0; p < lens[seq]; ++p) {
        const auto slot = tables[seq * max_blocks + p / bs] * bs + p % bs;
        const auto offset = slot * hkv * dim;
        contiguous_k[seq].insert(contiguous_k[seq].end(), k.begin() + offset, k.begin() + offset + hkv * dim);
        contiguous_v[seq].insert(contiguous_v[seq].end(), v.begin() + offset, v.begin() + offset + hkv * dim);
      }
    }
    std::array<double, 39> work{};
    const auto execute = [&] {
      return backend.attention(q_view, view(k.data(), {blocks, bs, hkv, dim}),
          view(v.data(), {blocks, bs, hkv, dim}), meta, 0.5f, view(work.data(), {39}),
          view(out.data(), {queries, hq, dim}));
    };
    ASSERT_TRUE(execute().ok());
    for (int seq = 0; seq < 3; ++seq) {
      for (int t = starts[seq]; t < starts[seq + 1]; ++t) {
        for (int h = 0; h < hq; ++h) {
          const auto offset = (t * hq + h) * dim;
          const auto expected = reference_attention(std::span(q).subspan(offset, dim),
              contiguous_k[seq], contiguous_v[seq], pos[t] + 1, hkv, h / (hq / hkv), 0.5f);
          EXPECT_EQ(max_abs_diff(std::span(out).subspan(offset, dim), expected), 0);
        }
      }
    }
    ++pos[0];
    EXPECT_EQ(execute().code(), StatusCode::kInvalidArgument);
    --pos[0];
    ++slots[0];
    EXPECT_EQ(execute().code(), StatusCode::kInvalidArgument);
  }
}

TEST(CpuAttention, EmptyTablesMayHaveHugeRowStride) {
  CpuRefBackend backend;
  int32_t starts[4]{}, lengths[3]{};
  const int64_t strides[] = {INT64_MAX, 1};
  auto tables = TensorView::make_strided(nullptr, DType::kI32, {3, 0}, strides);
  ASSERT_TRUE(tables.ok()) << tables.status();
  const auto empty_i32 = view(static_cast<int32_t*>(nullptr), {0});
  const auto empty_q = view(static_cast<float*>(nullptr), {0, 1, 2});
  float k[2]{}, v[2]{};
  const AttentionMetadata meta{3, 0, 0, 0, view(starts, {4}), view(lengths, {3}),
                               *tables, empty_i32, empty_i32};
  const auto status = backend.attention(empty_q, view(k, {1, 1, 1, 2}),
                                        view(v, {1, 1, 1, 2}), meta, 1.f, {}, empty_q);
  EXPECT_TRUE(status.ok()) << status;
}

TEST(CpuAttention, RejectsUnwrittenTrackedSlots) {
  CpuRefBackend backend;
  int32_t starts[] = {0, 1}, lengths[] = {1}, page[] = {0}, position[] = {0}, slot[] = {-1};
  uint8_t state[] = {0};
  const AttentionMetadata meta{1, 1, 1, 1, view(starts, {2}), view(lengths, {1}),
      view(page, {1, 1}), view(slot, {1}), view(position, {1}), state};
  float q[] = {1.f}, k[] = {1.f}, v[] = {4.f}, out[] = {-1.f};
  double work[1]{};
  const auto execute = [&] {
    return backend.attention(view(q, {1, 1, 1}), view(k, {1, 1, 1, 1}),
        view(v, {1, 1, 1, 1}), meta, 1.f, view(work, {1}), view(out, {1, 1, 1}));
  };
  EXPECT_EQ(execute().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(out[0], -1.f);
  state[0] = 1;
  EXPECT_TRUE(execute().ok());
  EXPECT_EQ(out[0], 4.f);
}

}  // namespace
}  // namespace ignis::test
