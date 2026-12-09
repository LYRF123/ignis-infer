#include <fstream>

#include "ignis/backend/cpu_ref_backend.h"
#include "ignis/runtime/generator.h"
#include "support/tiny_fixtures.h"

namespace ignis::test {
namespace {

TEST(Generator, GreedyChunkedPrefillMatchesFullRecompute) {
  ScopedTempDir dir;
  CpuRefBackend backend;
  ASSERT_TRUE(write_tiny_model(dir.path(), {TinyArch::kQwen3}).ok());
  auto full = LlamaFamilyModel::load_from_dir(dir.path(), backend, {20, 1, 32}).value();
  auto chunked = LlamaFamilyModel::load_from_dir(dir.path(), backend, {3, 1, 32}).value();
  auto generator = Generator::create(*chunked, backend, 4).value();
  const std::vector<int32_t> prompt{15, 2, 90, 32, 8, 1, 7};
  GenerationOptions options;
  options.max_new_tokens = 6;
  options.stop_on_eos = false;
  std::vector<int32_t> streamed;
  const auto result = generator.generate(prompt, options, [&](int32_t token) { streamed.push_back(token); });
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(result->finish_reason, "length");
  EXPECT_EQ(result->prompt_tokens, 7);
  EXPECT_EQ(streamed, result->output_ids);
  auto complete = prompt;
  const auto vocab = full->config().vocab_size;
  for (int i = 0; i < options.max_new_tokens; ++i) {
    const auto count = static_cast<int32_t>(complete.size());
    auto logits = forward_chunks(*full, complete, {&count, 1}, 4);
    ASSERT_TRUE(logits.ok()) << logits.status();
    complete.push_back(static_cast<int32_t>(argmax(std::span(*logits).last(vocab))));
  }
  EXPECT_EQ(result->output_ids, (std::vector<int32_t>(complete.begin() + prompt.size(), complete.end())));

  options.sampling = {0.9f, 13, 0.8f, 3120};
  auto first = generator.generate(prompt, options);
  auto second = generator.generate(prompt, options);
  ASSERT_TRUE(first.ok()) << first.status();
  ASSERT_TRUE(second.ok()) << second.status();
  EXPECT_EQ(first->output_ids, second->output_ids);
}

TEST(Generator, EndReasonsAndInputErrors) {
  ScopedTempDir dir;
  CpuRefBackend backend;
  ASSERT_TRUE(write_tiny_model(dir.path(), {}).ok());
  auto cfg = ModelConfig::from_file(dir.path() / "config.json").value();
  const auto weights = WeightStore::open_dir(dir.path()).value();
  const RuntimeLimits limits{4, 1, 8};
  auto model = LlamaFamilyModel::load(cfg, weights, backend, limits).value();
  const int32_t ids[] = {1, 2, 3, 4, 5, 6};
  auto generator = Generator::create(*model, backend, 4).value();
  GenerationOptions options;
  options.max_new_tokens = 1;
  options.stop_on_eos = false;
  auto greedy = generator.generate(ids, options);
  ASSERT_TRUE(greedy.ok()) << greedy.status();
  EXPECT_EQ(greedy->finish_reason, "length");
  ASSERT_EQ(greedy->output_ids.size(), 1u);

  cfg.eos_token_ids = greedy->output_ids;
  auto eos_model = LlamaFamilyModel::load(cfg, weights, backend, limits).value();
  auto eos_generator = Generator::create(*eos_model, backend, 4).value();
  options.max_new_tokens = 6;
  options.stop_on_eos = true;
  const auto eos = eos_generator.generate(ids, options);
  ASSERT_TRUE(eos.ok()) << eos.status();
  EXPECT_EQ(eos->finish_reason, "eos");
  EXPECT_EQ(eos->output_ids, greedy->output_ids);

  options.stop_on_eos = false;
  const auto limit = generator.generate(ids, options);
  ASSERT_TRUE(limit.ok()) << limit.status();
  EXPECT_EQ(limit->output_ids.size(), 2u);
  EXPECT_EQ(limit->finish_reason, "max_seq_len");
  EXPECT_EQ(generator.generate({}, options).status().code(), StatusCode::kInvalidArgument);
  const int32_t over[9]{};
  EXPECT_EQ(generator.generate(over, options).status().code(), StatusCode::kOutOfRange);

  options.extra_stop_ids = greedy->output_ids;
  EXPECT_EQ(generator.generate(ids, options)->finish_reason, "eos");
  options.max_new_tokens = 0;
  EXPECT_EQ(generator.generate(ids, options)->finish_reason, "length");
}

TEST(Generator, HybridGreedySamplingAndReuse) {
  ScopedTempDir dir;
  ASSERT_TRUE(write_tiny_qwen4_model(dir.path()).ok());
  {
    std::ofstream generation(dir.path() / "generation_config.json");
    generation << R"({"eos_token_id":[318,319]})";
    ASSERT_TRUE(generation.good());
  }
  CpuRefBackend backend({4});
  auto full = Qwen4Model::load_from_dir(dir.path(), backend, {24, 1, 32}).value();
  auto chunked = Qwen4Model::load_from_dir(dir.path(), backend, {5, 1, 32}).value();
  EXPECT_EQ(full->config().eos_token_ids, (std::vector<int32_t>{318, 319}));
  EXPECT_EQ(full->qwen4_config().text.eos_token_id, 319);
  EXPECT_EQ(Generator::create(*full, backend, 6).status().code(), StatusCode::kInvalidArgument);
  auto a = Generator::create(*full, backend, 4).value(), b = Generator::create(*chunked, backend, 4).value();
  const auto prompt = qwen4_prompt(17);
  GenerationOptions options;
  options.max_new_tokens = 7;
  options.stop_on_eos = false;
  for (const auto temp : {0.f, 0.85f}) {
    options.sampling = {temp, 11, 0.8f, 13579};
    const auto expected = a.generate(prompt, options);
    const auto generated = b.generate(prompt, options);
    const auto repeated = b.generate(prompt, options);
    ASSERT_TRUE(expected.ok()) << expected.status();
    ASSERT_TRUE(generated.ok()) << generated.status();
    ASSERT_TRUE(repeated.ok()) << repeated.status();
    EXPECT_EQ(expected->output_ids, generated->output_ids);
    EXPECT_EQ(expected->output_ids, repeated->output_ids);
    EXPECT_EQ(generated->finish_reason, "length");
  }
}

}  // namespace
}  // namespace ignis::test
