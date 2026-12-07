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
TEST(TokenizerGolden, OptionalLlama32) {
  const auto path = golden_dir() / "tokenizer/llama-3.2-1b.jsonl";
  if (!std::filesystem::is_regular_file(path)) GTEST_SKIP() << "Optional Llama-3.2 tokenizer not provisioned";
  compare(path);
}

}  // namespace
}  // namespace ignis::test
