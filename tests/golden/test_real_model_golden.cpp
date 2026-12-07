#include <algorithm>
#include <fstream>
#include <limits>

#include <nlohmann/json.hpp>

#include "ignis/backend/cpu_ref_backend.h"
#include "ignis/models/tokenizer.h"
#include "ignis/runtime/generator.h"
#include "support/tiny_fixtures.h"

namespace ignis::test {
namespace {
constexpr auto kFixture = "real/qwen2.5-0.5b/golden.safetensors";
constexpr auto kMeta = "real/qwen2.5-0.5b/meta.json";
using nlohmann::json;

struct Prompt {
  std::vector<int32_t> ids;
  std::vector<float> logits;
  int32_t prompt_len;
};
Prompt prompt(const SafetensorsFile& golden, int index) {
  const auto prefix = str_cat("p", index, ".");
  const auto ids = golden.view(prefix + "input_ids").value();
  const auto logits = golden.view(prefix + "logits").value();
  const auto len = golden.view(prefix + "prompt_len").value();
  const auto* input_data = ids.data_as<int32_t>();
  const auto* logits_data = logits.data_as<float>();
  return {{input_data, input_data + ids.numel()}, {logits_data, logits_data + logits.numel()},
          *len.data_as<int32_t>()};
}
json metadata() {
  std::ifstream file(golden_dir() / kMeta);
  return json::parse(file);
}
void compare_logits(std::span<const float> actual, const Prompt& golden, size_t vocab) {
  ASSERT_EQ(actual.size(), golden.logits.size());
  ASSERT_EQ(actual.size(), golden.ids.size() * vocab);
  for (size_t pos = 0; pos < golden.ids.size(); ++pos) {
    const auto got = actual.subspan(pos * vocab, vocab);
    const auto expected = std::span(golden.logits).subspan(pos * vocab, vocab);
    EXPECT_LE(max_abs_diff(got, expected), 1e-3f) << "position " << pos;
    const auto top = argmax(expected);
    const auto got_top = argmax(got);
    if (got_top != top) {
      float runner_up = -std::numeric_limits<float>::infinity();
      for (size_t i = 0; i < vocab; ++i) if (i != top) runner_up = std::max(runner_up, expected[i]);
      ADD_FAILURE() << "position " << pos << " got " << got_top << " expected " << top
                    << " golden margin " << expected[top] - runner_up;
    }
  }
}
void full_forward(int index) {
  IGNIS_GOLDEN_OR_SKIP(kFixture);
  IGNIS_GOLDEN_OR_SKIP(kMeta);
  const auto meta = metadata();
  const std::filesystem::path model_dir = meta.at("model_dir").get<std::string>();
  const auto golden = load_golden(kFixture);
  ASSERT_TRUE(golden.ok()) << golden.status();
  const auto expected = prompt(*golden, index);
  CpuRefBackend backend;
  auto model = LlamaFamilyModel::load_from_dir(model_dir, backend, {48, 1, 48});
  ASSERT_TRUE(model.ok()) << model.status();
  const auto tok = Tokenizer::from_file(model_dir / "tokenizer.json");
  ASSERT_TRUE(tok.ok()) << tok.status();
  auto ids = tok->encode(meta.at("prompts").at(index).at("text").get<std::string>(), true);
  ASSERT_TRUE(ids.ok()) << ids.status();
  if (ids->size() > 32) ids->resize(32);
  EXPECT_EQ(*ids, (std::vector<int32_t>(expected.ids.begin(), expected.ids.begin() + expected.prompt_len)));
  const auto count = static_cast<int32_t>(expected.ids.size());
  auto actual = forward_chunks(**model, expected.ids, {&count, 1});
  ASSERT_TRUE(actual.ok()) << actual.status();
  compare_logits(*actual, expected, (*model)->config().vocab_size);
}

TEST(RealGolden, FullForwardP0) { full_forward(0); }
TEST(RealGolden, FullForwardP1) { full_forward(1); }
TEST(RealGolden, FullForwardP2) { full_forward(2); }

TEST(RealGolden, PagedDecodeP0) {
  IGNIS_GOLDEN_OR_SKIP(kFixture);
  IGNIS_GOLDEN_OR_SKIP(kMeta);
  CpuRefBackend backend;
  const auto meta = metadata();
  auto model = LlamaFamilyModel::load_from_dir(meta.at("model_dir").get<std::string>(), backend, {48, 1, 48});
  ASSERT_TRUE(model.ok()) << model.status();
  const auto golden = load_golden(kFixture);
  ASSERT_TRUE(golden.ok()) << golden.status();
  const auto expected = prompt(*golden, 0);
  ASSERT_EQ(expected.ids.size(), static_cast<size_t>(expected.prompt_len + 8));
  const int32_t chunks[] = {expected.prompt_len, 1, 1, 1, 1, 1, 1, 1, 1};
  auto actual = forward_chunks(**model, expected.ids, chunks);
  ASSERT_TRUE(actual.ok()) << actual.status();
  compare_logits(*actual, expected, (*model)->config().vocab_size);
}

TEST(RealGolden, GreedyEightTokensP1) {
  IGNIS_GOLDEN_OR_SKIP(kFixture);
  IGNIS_GOLDEN_OR_SKIP(kMeta);
  CpuRefBackend backend;
  const auto meta = metadata();
  auto model = LlamaFamilyModel::load_from_dir(meta.at("model_dir").get<std::string>(), backend, {48, 1, 48});
  ASSERT_TRUE(model.ok()) << model.status();
  const auto golden = load_golden(kFixture);
  ASSERT_TRUE(golden.ok()) << golden.status();
  const auto expected = prompt(*golden, 1);
  ASSERT_EQ(expected.ids.size(), static_cast<size_t>(expected.prompt_len + 8));
  auto generator = Generator::create(**model, backend);
  ASSERT_TRUE(generator.ok()) << generator.status();
  GenerationOptions options;
  options.max_new_tokens = 8;
  options.stop_on_eos = false;
  const auto prompt_ids = std::span(expected.ids).first(expected.prompt_len);
  const auto actual = generator->generate(prompt_ids, options);
  ASSERT_TRUE(actual.ok()) << actual.status();
  EXPECT_EQ(actual->output_ids, (std::vector<int32_t>(expected.ids.begin() + expected.prompt_len, expected.ids.end())));
}
}  // namespace
}  // namespace ignis::test
