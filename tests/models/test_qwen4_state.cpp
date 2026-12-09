#include <cmath>
#include <cstring>

#include "ignis/backend/cpu_ref_backend.h"
#include "support/tiny_fixtures.h"

namespace ignis::test {
namespace {

TEST(Qwen4State, AcquireResetReleaseAndRecycle) {
  ScopedTempDir dir;
  ASSERT_TRUE(write_tiny_qwen4_model(dir.path()).ok());
  CpuRefBackend backend;
  auto model = Qwen4Model::load_from_dir(dir.path(), backend, {16, 1, 16}).value();
  auto run = Qwen4Run::create(*model, 1).value();
  auto& state = static_cast<Qwen4StateStore&>(*run.state);
  const auto& cfg = model->qwen4_config().text;
  const auto initial = qwen4_state_bytes(cfg, state);
  EXPECT_EQ(initial.size(), state.bytes());
  EXPECT_EQ(state.owner(), model.get());
  EXPECT_EQ(state.tokens(run.slot), 0);
  EXPECT_EQ(state.tokens(-1), -1);
  EXPECT_EQ(state.ple_ctx(0).data_as<int32_t>()[0], cfg.eos_token_id);
  EXPECT_EQ(state.acquire().status().code(), StatusCode::kResourceExhausted);
  EXPECT_EQ(state.release(-1).code(), StatusCode::kInvalidArgument);
  const auto ids = qwen4_prompt(13);
  const int32_t last = 12;
  const auto expected = run.step(ids, {&last, 1}).value();
  const auto updated = qwen4_state_bytes(cfg, state);
  EXPECT_NE(updated, initial);
  EXPECT_EQ(state.tokens(run.slot), 13);
  ASSERT_TRUE(state.reset(run.slot).ok());
  EXPECT_EQ(initial, qwen4_state_bytes(cfg, state));
  EXPECT_FALSE(state.poisoned(run.slot));
  const auto reset_logits = run.step(ids, {&last, 1}).value();
  EXPECT_EQ(std::memcmp(expected.data(), reset_logits.data(), expected.size() * sizeof(float)), 0);
  ASSERT_TRUE(state.release(run.slot).ok());
  EXPECT_EQ(state.tokens(run.slot), -1);
#if defined(IGNIS_DEBUG_POISON)
  EXPECT_TRUE(std::isnan(state.delta_S(0).data_as<float>()[0]));
  EXPECT_TRUE(state.poisoned(run.slot));
#endif
  EXPECT_EQ(state.release(run.slot).code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(state.reset(run.slot).code(), StatusCode::kInvalidArgument);
  ASSERT_EQ(state.acquire().value(), run.slot);
  EXPECT_EQ(initial, qwen4_state_bytes(cfg, state));
  const auto recycled = run.step(ids, {&last, 1}).value();
  EXPECT_EQ(std::memcmp(expected.data(), recycled.data(), expected.size() * sizeof(float)), 0);
  EXPECT_EQ(updated, qwen4_state_bytes(cfg, state));
}

TEST(Qwen4State, WrongContextAndOwnerLeaveStateAndKvUnchanged) {
  ScopedTempDir dir;
  ASSERT_TRUE(write_tiny_qwen4_model(dir.path()).ok());
  CpuRefBackend backend;
  auto model = Qwen4Model::load_from_dir(dir.path(), backend, {16, 1, 16}).value();
  auto other = Qwen4Model::load_from_dir(dir.path(), backend, {16, 1, 16}).value();
  auto run = Qwen4Run::create(*model, 1).value();
  auto other_run = Qwen4Run::create(*other, 1).value();
  auto& state = static_cast<Qwen4StateStore&>(*run.state);
  const auto& cfg = model->qwen4_config().text;
  const auto prompt = qwen4_prompt(9);
  int32_t last = 7;
  ASSERT_TRUE(run.step(std::span(prompt).first(8), {&last, 1}).ok());
  const auto before = qwen4_state_bytes(cfg, state);
  const auto cache = qwen4_cache_bytes(run.cache);
  float logits[320]{};
  last = 0;
  SingleBatch bad{std::span<const int32_t>(prompt).last(1), 7, run.pages, 16, {&last, 1}};
  EXPECT_EQ(model->forward(bad.view(&state, &run.slot), run.cache, run.arena, view(logits, {1, 320})).code(),
            StatusCode::kFailedPrecondition);
  SingleBatch good{std::span<const int32_t>(prompt).last(1), 8, run.pages, 16, {&last, 1}};
  EXPECT_EQ(model->forward(good.view(other_run.state.get(), &other_run.slot), run.cache, run.arena,
                           view(logits, {1, 320})).code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(before, qwen4_state_bytes(cfg, state));
  EXPECT_EQ(cache, qwen4_cache_bytes(run.cache));
  EXPECT_EQ(state.tokens(run.slot), 8);
}

TEST(Qwen4State, FailureAfterMutationPoisonsOnlyParticipatingSlot) {
  ScopedTempDir dir;
  ASSERT_TRUE(write_tiny_qwen4_model(dir.path()).ok());
  const bf16_t nan{0x7fc0};
  ASSERT_TRUE(overwrite_fixture_tensor(dir.path(), "layers.0.mlp.gate.weight",
                                       std::as_bytes(std::span(&nan, 1))).ok());
  CpuRefBackend backend;
  auto model = Qwen4Model::load_from_dir(dir.path(), backend, {16, 1, 16}).value();
  auto run = Qwen4Run::create(*model, 1, 2).value();
  auto& state = static_cast<Qwen4StateStore&>(*run.state);
  const auto canary_slot = state.acquire().value();
  const auto& config = model->qwen4_config().text;
  const auto canary = qwen4_state_bytes(config, state, canary_slot);
  const auto prompt = qwen4_prompt(13);
  const int32_t last = 12;
  EXPECT_EQ(run.step(prompt, {&last, 1}).status().code(), StatusCode::kDataLoss);
  EXPECT_TRUE(state.poisoned(run.slot));
  EXPECT_FALSE(state.poisoned(canary_slot));
  EXPECT_EQ(state.tokens(run.slot), 0);
  EXPECT_EQ(qwen4_state_bytes(config, state, canary_slot), canary);
  EXPECT_EQ(run.step(prompt, {&last, 1}).status().code(), StatusCode::kFailedPrecondition);
  EXPECT_TRUE(state.reset(run.slot).ok());
  EXPECT_FALSE(state.poisoned(run.slot));
  EXPECT_EQ(qwen4_state_bytes(config, state, run.slot), canary);
}

}  // namespace
}  // namespace ignis::test
