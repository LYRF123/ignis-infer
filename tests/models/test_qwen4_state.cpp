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

TEST(Qwen4State, InjectedFailureBeforeAndAfterFirstStatefulOp) {
  struct FaultingBackend final : Backend {
    CpuRefBackend inner;
    int32_t gemm_calls = 0;
    int32_t fail_on_gemm = 0;
    std::string_view name() const noexcept override { return inner.name(); }
    Device device() const noexcept override { return inner.device(); }
    Status embedding(const TensorView& ids, const TensorView& table, const TensorView& out) override {
      return inner.embedding(ids, table, out);
    }
    Status rmsnorm_residual(const TensorView& x, const TensorView& residual, const TensorView& weight,
                            float eps, const TensorView& out) override {
      return inner.rmsnorm_residual(x, residual, weight, eps, out);
    }
    Status qk_norm_rope_kv_write(const TensorView& qkv, const TensorView& qn, const TensorView& kn,
                                 float eps, const TensorView& rc, const TensorView& rs,
                                 const AttentionMetadata& meta, const TensorView& qo,
                                 const TensorView& kc, const TensorView& vc) override {
      return inner.qk_norm_rope_kv_write(qkv, qn, kn, eps, rc, rs, meta, qo, kc, vc);
    }
    size_t attention_workspace_bytes(int32_t m, int32_t h) const noexcept override {
      return inner.attention_workspace_bytes(m, h);
    }
    Status attention(const TensorView& q, const TensorView& kc, const TensorView& vc,
                     const AttentionMetadata& meta, float scale, const TensorView& ws,
                     const TensorView& out) override {
      return inner.attention(q, kc, vc, meta, scale, ws, out);
    }
    Status gemm(const TensorView& a, const TensorView& w, const TensorView& bias,
                const TensorView& out) override {
      if (++gemm_calls == fail_on_gemm) return internal_error("injected gemm failure");
      return inner.gemm(a, w, bias, out);
    }
    Status silu_mul(const TensorView& x, const TensorView& out) override {
      return inner.silu_mul(x, out);
    }
    size_t sample_workspace_bytes(int32_t b, int64_t v) const noexcept override {
      return inner.sample_workspace_bytes(b, v);
    }
    Status sample(const TensorView& logits, std::span<const SamplingParams> params,
                  std::span<const uint64_t> steps, const TensorView& ws,
                  const TensorView& out_ids) override {
      return inner.sample(logits, params, steps, ws, out_ids);
    }
    Status gemm_block_fp8(const TensorView& a, const Fp8BlockWeightView& w,
                          const TensorView& out) override {
      return inner.gemm_block_fp8(a, w, out);
    }
    Qwen4Ops* qwen4_ops() noexcept override { return inner.qwen4_ops(); }
  };

  // Verify the M0 zero-argument factory symbol/type stays intact.
  std::unique_ptr<Backend> (*zero_arg_factory)() = &make_cpu_ref_backend;
  ASSERT_NE(zero_arg_factory(), nullptr);

  ScopedTempDir dir;
  ASSERT_TRUE(write_tiny_qwen4_model(dir.path()).ok());
  FaultingBackend backend;
  auto model = Qwen4Model::load_from_dir(dir.path(), backend, {16, 1, 16}).value();
  auto run = Qwen4Run::create(*model, 1, 2).value();
  auto& state = static_cast<Qwen4StateStore&>(*run.state);
  const auto canary_slot = state.acquire().value();
  const auto& config = model->qwen4_config().text;
  const auto prompt = qwen4_prompt(6);
  const int32_t first_last = 3;
  ASSERT_TRUE(run.step(std::span<const int32_t>(prompt).first(4), {&first_last, 1}).ok());

  const auto state_before = qwen4_state_bytes(config, state);
  const auto cache_before = qwen4_cache_bytes(run.cache);
  const int32_t next_last = 0;

  // First gemm in layer 0 is delta's in_proj_qkv (scratch-only, before causal_conv_silu).
  backend.gemm_calls = 0;
  backend.fail_on_gemm = 1;
  EXPECT_EQ(run.step(std::span<const int32_t>(prompt).subspan(4, 1), {&next_last, 1}).status().code(),
            StatusCode::kInternal);
  EXPECT_FALSE(state.poisoned(run.slot));
  EXPECT_EQ(state.tokens(run.slot), 4);
  EXPECT_EQ(qwen4_state_bytes(config, state), state_before);
  EXPECT_EQ(qwen4_cache_bytes(run.cache), cache_before);

  // Without injected faults, the unpoisoned slot succeeds on retry.
  backend.fail_on_gemm = 0;
  ASSERT_TRUE(run.step(std::span<const int32_t>(prompt).subspan(4, 1), {&next_last, 1}).ok());
  EXPECT_EQ(state.tokens(run.slot), 5);

  // Second gemm in layer 0 is delta's in_proj_z (after causal_conv_silu mutated delta_conv).
  const auto canary_before = qwen4_state_bytes(config, state, canary_slot);
  backend.gemm_calls = 0;
  backend.fail_on_gemm = 2;
  EXPECT_EQ(run.step(std::span<const int32_t>(prompt).subspan(5, 1), {&next_last, 1}).status().code(),
            StatusCode::kInternal);
  EXPECT_TRUE(state.poisoned(run.slot));
  EXPECT_FALSE(state.poisoned(canary_slot));
  EXPECT_EQ(qwen4_state_bytes(config, state, canary_slot), canary_before);

  ScopedTempDir one_tap_dir;
  ASSERT_TRUE(write_tiny_qwen4_model(one_tap_dir.path(), {.linear_conv_kernel_dim = 1}).ok());
  auto one_tap = Qwen4Model::load_from_dir(one_tap_dir.path(), backend, {16, 1, 16}).value();
  auto one_tap_run = Qwen4Run::create(*one_tap, 1).value();
  auto& one_tap_state = static_cast<Qwen4StateStore&>(*one_tap_run.state);
  const auto& one_tap_config = one_tap->qwen4_config().text;
  const auto initial_state = qwen4_state_bytes(one_tap_config, one_tap_state);
  const auto initial_cache = qwen4_cache_bytes(one_tap_run.cache);
  const auto token = std::span<const int32_t>(prompt).first(1);

  // A one-tap convolution has no history to write before in_proj_z.
  backend.gemm_calls = 0;
  backend.fail_on_gemm = 2;
  EXPECT_EQ(one_tap_run.step(token, {&next_last, 1}).status().code(), StatusCode::kInternal);
  EXPECT_FALSE(one_tap_state.poisoned(one_tap_run.slot));
  EXPECT_EQ(one_tap_state.tokens(one_tap_run.slot), 0);
  EXPECT_EQ(qwen4_state_bytes(one_tap_config, one_tap_state), initial_state);
  EXPECT_EQ(qwen4_cache_bytes(one_tap_run.cache), initial_cache);

  // The output projection follows the recurrent state update.
  backend.gemm_calls = 0;
  backend.fail_on_gemm = 5;
  EXPECT_EQ(one_tap_run.step(token, {&next_last, 1}).status().code(), StatusCode::kInternal);
  EXPECT_TRUE(one_tap_state.poisoned(one_tap_run.slot));
}

}  // namespace
}  // namespace ignis::test
