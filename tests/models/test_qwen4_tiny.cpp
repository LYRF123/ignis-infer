#include <cstring>
#include <numeric>

#include "ignis/backend/cpu_ref_backend.h"
#include "support/tiny_fixtures.h"

namespace ignis::test {
namespace {

struct ChunkResult {
  std::vector<float> logits;
  std::vector<std::byte> state;
};

ChunkResult run_chunks(Qwen4Model& model, std::span<const int32_t> ids, std::span<const int32_t> chunks) {
  auto run = Qwen4Run::create(model, 10, 1, 4).value();
  ChunkResult result;
  int32_t offset = 0;
  for (const auto count : chunks) {
    std::vector<int32_t> indices(count);
    std::iota(indices.begin(), indices.end(), 0);
    auto logits = run.step(ids.subspan(offset, count), indices);
    EXPECT_TRUE(logits.ok()) << logits.status();
    if (!logits.ok()) return {};
    result.logits.insert(result.logits.end(), logits->begin(), logits->end());
    offset += count;
    EXPECT_EQ(run.arena.used(), 0u);
  }
  if (chunks.size() == 1) {
    EXPECT_EQ(run.arena.high_water(), model.arena_bytes());
  }
  result.state = qwen4_state_bytes(model.qwen4_config().text, static_cast<const Qwen4StateStore&>(*run.state));
  return result;
}

TEST(Qwen4Tiny, InvariantsChunkingAndThreads) {
  ScopedTempDir dir;
  ASSERT_TRUE(write_tiny_qwen4_model(dir.path()).ok());
  const auto prompt = qwen4_prompt(40);
  const std::vector<std::vector<int32_t>> cuts = {
      {40}, std::vector<int32_t>(40, 1), {3, 5, 1, 7, 13, 11}, {1, 1, 38},
      {12, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
      {11, 1, 1, 27}};
  ChunkResult expected;
  for (const auto threads : {1, 2, 4}) {
    CpuRefBackend backend({threads});
    auto model = Qwen4Model::load_from_dir(dir.path(), backend, {40, 1, 40}).value();
    for (const auto& chunks : cuts) {
      const auto result = run_chunks(*model, prompt, chunks);
      ASSERT_EQ(result.logits.size(), 40u * 320);
      if (expected.logits.empty()) expected = result;
      EXPECT_EQ(std::memcmp(expected.logits.data(), result.logits.data(), result.logits.size() * sizeof(float)), 0);
      EXPECT_EQ(expected.state, result.state);
    }
  }
}

TEST(Qwen4Tiny, InvariantsMixedBatchAndValidation) {
  ScopedTempDir dir;
  ASSERT_TRUE(write_tiny_qwen4_model(dir.path()).ok());
  CpuRefBackend backend({4});
  auto model = Qwen4Model::load_from_dir(dir.path(), backend, {16, 2, 16}).value();
  auto mixed = Qwen4Run::create(*model, 4, 3, 8).value();
  auto a = Qwen4Run::create(*model, 2, 1, 8).value();
  auto b = Qwen4Run::create(*model, 2, 1, 8).value();
  const auto ids_a = qwen4_prompt(16);
  std::vector<int32_t> ids_b(ids_a.rbegin(), ids_a.rend());
  auto& state = static_cast<Qwen4StateStore&>(*mixed.state);
  const auto& cfg = model->qwen4_config().text;
  const auto slot_b = state.acquire().value();
  const auto unused = state.acquire().value();
  state.index_tail(0).select(0, unused).value().data_as<float>()[0] = 123.75f;
  const auto canary = qwen4_state_bytes(cfg, state, unused);
  const auto run_pair = [&](int32_t pa, int32_t na, int32_t pb, int32_t nb, bool invalid) {
    int32_t starts[] = {0, na, na + nb}, lens[] = {pa + na, pb + nb};
    int32_t batch_slots[] = {mixed.slot, invalid ? mixed.slot : slot_b};
    std::vector<int32_t> tokens, positions, mapping, indices;
    for (int32_t seq = 0; seq < 2; ++seq) {
      const auto& ids = seq == 0 ? ids_a : ids_b;
      const auto pos = seq == 0 ? pa : pb;
      const auto n = seq == 0 ? na : nb;
      for (auto i = pos; i < pos + n; ++i) {
        tokens.push_back(ids[i]);
        positions.push_back(i);
        mapping.push_back(mixed.pages[2 * seq + i / 8] * 8 + i % 8);
      }
    }
    indices.resize(na + nb);
    std::iota(indices.begin(), indices.end(), 0);
    std::vector<float> logits(indices.size() * 320);
    const int32_t t = na + nb;
    ForwardBatch batch{view(tokens.data(), {t}),
        {2, t, std::max(na, nb), std::max(lens[0], lens[1]), view(starts, {3}), view(lens, {2}),
         view(mixed.pages.data(), {2, 2}), view(mapping.data(), {t}), view(positions.data(), {t})},
        view(indices.data(), {t}), &state, view(batch_slots, {2})};
    const auto out = view(logits.data(), {t, 320});
    if (invalid) {
      const auto before = qwen4_state_bytes(cfg, state);
      const auto cache_before = qwen4_cache_bytes(mixed.cache);
      EXPECT_EQ(model->forward(batch, mixed.cache, mixed.arena, out).code(), StatusCode::kInvalidArgument);
      EXPECT_EQ(before, qwen4_state_bytes(cfg, state));
      EXPECT_EQ(cache_before, qwen4_cache_bytes(mixed.cache));
    } else {
      const auto status = model->forward(batch, mixed.cache, mixed.arena, out);
      ASSERT_TRUE(status.ok()) << status;
      const auto la = a.step(std::span(ids_a).subspan(pa, na), std::span(indices).first(na)).value();
      const auto lb = b.step(std::span(ids_b).subspan(pb, nb), std::span(indices).first(nb)).value();
      EXPECT_EQ(std::memcmp(logits.data(), la.data(), la.size() * sizeof(float)), 0);
      EXPECT_EQ(std::memcmp(logits.data() + la.size(), lb.data(), lb.size() * sizeof(float)), 0);
    }
  };
  run_pair(0, 12, 0, 2, false);
  run_pair(12, 1, 2, 10, true);
  run_pair(12, 1, 2, 10, false);
  run_pair(13, 3, 12, 4, false);
  EXPECT_EQ(state.tokens(mixed.slot), 16);
  EXPECT_EQ(state.tokens(slot_b), 16);
  EXPECT_EQ(canary, qwen4_state_bytes(cfg, state, unused));
  EXPECT_EQ(qwen4_state_bytes(cfg, state, mixed.slot),
            qwen4_state_bytes(cfg, static_cast<const Qwen4StateStore&>(*a.state), a.slot));
  EXPECT_EQ(qwen4_state_bytes(cfg, state, slot_b),
            qwen4_state_bytes(cfg, static_cast<const Qwen4StateStore&>(*b.state), b.slot));
}

}  // namespace
}  // namespace ignis::test
