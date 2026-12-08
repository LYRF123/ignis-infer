#include <cstdlib>
#include <fstream>

#include <nlohmann/json.hpp>

#include "ignis/models/tokenizer.h"
#include "support/test_env.h"

namespace ignis::test {
namespace {
using nlohmann::json;

void compare(const std::filesystem::path& path) {
  std::ifstream input(path);
  ASSERT_TRUE(input) << path;
  std::string line;
  ASSERT_TRUE(static_cast<bool>(std::getline(input, line)));
  const auto meta = json::parse(line).at("meta");
  const auto tok = Tokenizer::from_file(meta.at("tokenizer_json").get<std::string>());
  ASSERT_TRUE(tok.ok()) << tok.status();
  size_t cases = 0;
  while (std::getline(input, line)) {
    const auto sample = json::parse(line);
    const auto text = sample.at("text").get<std::string>();
    const auto expected = sample.at("ids").get<std::vector<int32_t>>();
    SCOPED_TRACE(str_cat("case ", cases++, " ", sample.at("text").dump(), " add_special_tokens=",
                         sample.at("add_special_tokens").dump()));
    auto ids = tok->encode(text, sample.at("add_special_tokens").get<bool>());
    ASSERT_TRUE(ids.ok()) << ids.status();
    ASSERT_EQ(*ids, expected);
    for (const bool skip : {false, true}) {
      const auto decoded = tok->decode(*ids, skip);
      ASSERT_TRUE(decoded.ok()) << decoded.status();
      EXPECT_EQ(*decoded, sample.at(skip ? "decoded_skip" : "decoded").get<std::string>());
    }
    if (testing::Test::HasFailure()) return;
  }
  EXPECT_GE(cases, 2120u);
}

TEST(TokenizerGolden, Qwen25) {
  IGNIS_GOLDEN_OR_SKIP("tokenizer/qwen2.5-0.5b.jsonl");
  compare(golden_dir() / "tokenizer/qwen2.5-0.5b.jsonl");
}
TEST(TokenizerGolden, Qwen3) {
  IGNIS_GOLDEN_OR_SKIP("tokenizer/qwen3-0.6b.jsonl");
  compare(golden_dir() / "tokenizer/qwen3-0.6b.jsonl");
}
TEST(Qwen4TokenizerGolden, CompatibilityAndTiktoken) {
  const auto path = golden_dir() / "qwen4" / "tokenizer.json";
  const char* dir = std::getenv("IGNIS_GOLDEN_DIR");
  if (!dir || !*dir || !std::filesystem::is_regular_file(path)) {
    if (std::getenv("IGNIS_REQUIRE_QWEN4")) FAIL() << "Missing golden " << path;
    GTEST_SKIP() << "Missing golden " << path;
  }
  std::ifstream input(path);
  ASSERT_TRUE(input);
  const auto golden = json::parse(input);
  const auto tok = Tokenizer::from_model_dir(golden.at("model_dir").get<std::string>());
  ASSERT_TRUE(tok.ok()) << tok.status();
  EXPECT_EQ(tok->token_to_id("Reason"), 24342);
  const auto& cases = golden.at("cases");
  ASSERT_GE(cases.size(), 20u);
  size_t differences = 0;
  for (const auto& sample : cases) {
    const auto& text = sample.at("text").get_ref<const std::string&>();
    SCOPED_TRACE(sample.at("text").dump());
    const auto compat = sample.at("ids").get<std::vector<int32_t>>();
    const auto tiktoken = sample.at("tiktoken_ids").get<std::vector<int32_t>>();
    const auto encoded = tok->encode(text, false);
    ASSERT_TRUE(encoded.ok()) << encoded.status();
    ASSERT_EQ(*encoded, compat);
    if (compat == tiktoken) {
      EXPECT_EQ(*encoded, tiktoken);
    } else {
      ++differences;
    }
    EXPECT_EQ(tok->decode(*encoded, false).value(), text);
  }
  RecordProperty("compat_tiktoken_differences", static_cast<int>(differences));
  EXPECT_EQ(differences, golden.at("differences").get<size_t>());
}

TEST(TokenizerGolden, OptionalLlama32) {
  const auto path = golden_dir() / "tokenizer/llama-3.2-1b.jsonl";
  if (!std::filesystem::is_regular_file(path)) GTEST_SKIP() << "Optional Llama-3.2 tokenizer not provisioned";
  compare(path);
}

}  // namespace
}  // namespace ignis::test
