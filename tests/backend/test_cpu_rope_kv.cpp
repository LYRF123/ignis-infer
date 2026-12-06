#include <cmath>

#include "ignis/backend/cpu_ref_backend.h"
#include "support/reference_ops.h"
#include "support/test_env.h"

namespace ignis::test {
namespace {

TEST(CpuRopeKv, NormRotateHalfWriteAndSkip) {
  CpuRefBackend backend;
  constexpr int64_t tokens = 2, hq = 2, hkv = 1, dim = 4, width = (hq + 2 * hkv) * dim;
  std::array<float, tokens * width> qkv{};
  for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = static_cast<float>(i + 1) / 10;
  const float cosine[] = {1, 1, 0.6f, 0.8f};
  const float sine[] = {0, 0, 0.8f, 0.6f};
  int32_t positions[] = {1, 0};
  int32_t slots[] = {1, -1};
  const float norm[] = {0.9f, 1.2f, 1.4f, 0.8f};
  std::array<float, tokens * hq * dim> qs{};
  std::array<float, 2 * dim> ks{}, vs{};
  ks.fill(-1);
  vs.fill(-1);
  AttentionMetadata meta;
  meta.num_tokens = tokens;
  meta.positions = view(positions, {tokens});
  meta.slot_mapping = view(slots, {tokens});
  const auto w = view(norm, {dim});
  constexpr float eps = 1e-6f;
  const auto execute = [&](const TensorView& weight) {
    return backend.qk_norm_rope_kv_write(view(qkv.data(), {tokens, width}), weight, weight, eps,
        view(cosine, {2, 2}), view(sine, {2, 2}), meta, view(qs.data(), {tokens, hq, dim}),
        view(ks.data(), {1, 2, hkv, dim}), view(vs.data(), {1, 2, hkv, dim}));
  };
  for (bool use_norm : {false, true}) {
    ASSERT_TRUE(execute(use_norm ? w : TensorView()).ok());
    for (int64_t t = 0; t < tokens; ++t) {
      const auto phase = positions[t] * 2;
      for (int64_t h = 0; h <= hq; ++h) {
        const auto raw = std::span<const float>(qkv).subspan(t * width + h * dim, dim);
        const auto x = use_norm ? reference_norm(raw, norm, eps) : std::vector<float>(raw.begin(), raw.end());
        if (t == 1 && h == hq) continue;
        const auto* out = h == hq ? ks.data() + dim : qs.data() + (t * hq + h) * dim;
        for (int i = 0; i < 2; ++i) {
          EXPECT_EQ(out[i], x[i] * cosine[phase + i] - x[i + 2] * sine[phase + i]);
          EXPECT_EQ(out[i + 2], x[i + 2] * cosine[phase + i] + x[i] * sine[phase + i]);
        }
      }
    }
    for (int i = 0; i < dim; ++i) {
      EXPECT_EQ(ks[i], -1);
      EXPECT_EQ(vs[i], -1);
      EXPECT_EQ(vs[i + dim], qkv[(hq + hkv) * dim + i]);
    }
  }
  slots[1] = slots[0];
  EXPECT_EQ(execute(w).code(), StatusCode::kInvalidArgument);
  slots[1] = -1;
  positions[0] = 2;
  EXPECT_EQ(execute(w).code(), StatusCode::kOutOfRange);
  positions[0] = 1;
  slots[0] = 2;
  EXPECT_EQ(execute(w).code(), StatusCode::kOutOfRange);
}

TEST(CpuRopeKv, RejectsAliasesEvenWithNonEmptySlotStateAndLeavesCacheIntact) {
  CpuRefBackend backend;
  constexpr int64_t tokens = 2, hq = 1, hkv = 1, dim = 4, width = (hq + 2 * hkv) * dim;
  std::array<float, tokens * width> qkv{};
  qkv.fill(2.5f);
  const float cosine[] = {1, 1, 1, 1};
  const float sine[] = {0, 0, 0, 0};
  std::array<float, tokens * hq * dim> qs{};
  std::array<float, 4 * dim> ks{}, vs{};
  ks.fill(-7.0f);
  vs.fill(-9.0f);
  const auto orig_k = ks;
  const auto orig_v = vs;
  std::array<uint8_t, 4> fake_slot_state{1, 1, 1, 1};

  // Case 1: duplicate slot across two sequences with nonempty public kv_slot_state.
  int32_t starts[] = {0, 1, 2};
  int32_t seq_lens[] = {1, 1};
  int32_t block_tables[] = {0, 0};
  int32_t positions[] = {0, 0};
  int32_t slots[] = {0, 0};
  AttentionMetadata meta;
  meta.num_seqs = 2;
  meta.num_tokens = tokens;
  meta.max_query_len = 1;
  meta.max_seq_len = 1;
  meta.query_start_loc = view(starts, {3});
  meta.seq_lens = view(seq_lens, {2});
  meta.block_tables = view(block_tables, {2, 1});
  meta.positions = view(positions, {tokens});
  meta.slot_mapping = view(slots, {tokens});
  meta.kv_slot_state = fake_slot_state;
  EXPECT_EQ(backend.qk_norm_rope_kv_write(view(qkv.data(), {tokens, width}), {}, {}, 1e-6f,
                                          view(cosine, {2, 2}), view(sine, {2, 2}), meta,
                                          view(qs.data(), {tokens, hq, dim}),
                                          view(ks.data(), {2, 2, hkv, dim}),
                                          view(vs.data(), {2, 2, hkv, dim}))
                .code(),
            StatusCode::kInvalidArgument);
  EXPECT_EQ(ks, orig_k);
  EXPECT_EQ(vs, orig_v);

  // Case 2: single sequence repeating page 0 aliases earlier context even with nonempty slot state.
  int32_t seq1_starts[] = {0, 1};
  int32_t seq1_lens[] = {3};
  int32_t seq1_tables[] = {0, 0};
  int32_t seq1_pos[] = {2};
  int32_t seq1_slots[] = {0};
  AttentionMetadata rep;
  rep.num_seqs = 1;
  rep.num_tokens = 1;
  rep.max_query_len = 1;
  rep.max_seq_len = 3;
  rep.query_start_loc = view(seq1_starts, {2});
  rep.seq_lens = view(seq1_lens, {1});
  rep.block_tables = view(seq1_tables, {1, 2});
  rep.positions = view(seq1_pos, {1});
  rep.slot_mapping = view(seq1_slots, {1});
  rep.kv_slot_state = fake_slot_state;
  const float cos3[] = {1, 1, 1, 1, 1, 1};
  const float sin3[] = {0, 0, 0, 0, 0, 0};
  EXPECT_EQ(backend.qk_norm_rope_kv_write(view(qkv.data(), {1, width}), {}, {}, 1e-6f,
                                          view(cos3, {3, 2}), view(sin3, {3, 2}), rep,
                                          view(qs.data(), {1, hq, dim}),
                                          view(ks.data(), {2, 2, hkv, dim}),
                                          view(vs.data(), {2, 2, hkv, dim}))
                .code(),
            StatusCode::kInvalidArgument);
  EXPECT_EQ(ks, orig_k);
  EXPECT_EQ(vs, orig_v);
}
}  // namespace
}  // namespace ignis::test
