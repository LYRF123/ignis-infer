#include <fstream>
#include <nlohmann/json.hpp>

#include "ignis/models/synthetic.h"
#include "ignis/models/tokenizer.h"
#include "models/tokenizer/pretokenizer.h"
#include "models/tokenizer/unicode.h"
#include "support/test_env.h"

namespace ignis::test {
namespace {
using detail::PretokenizerKind;

TEST(PretokenizerQwen4, UnicodeMarksAndOptionalPrefix) {
  struct Example {
    std::string_view input;
    std::vector<std::string_view> qwen4, qwen2;
  };
  const Example cases[] = {
      {"a\u0301b", {"a\u0301b"}, {"a", "\u0301b"}},
      {"x \u0301y", {"x", " \u0301y"}, {"x", " \u0301", "y"}},
      {"!\u0301a", {"!\u0301a"}, {"!\u0301", "a"}},
      {"9\u0301", {"9", "\u0301"}, {"9", "\u0301"}},
      {"\u0301?\u0302", {"\u0301", "?\u0302"}, {"\u0301?\u0302"}},
  };
  for (const auto& example : cases) {
    EXPECT_EQ(detail::pretokenize(example.input, PretokenizerKind::kQwen4), example.qwen4);
    EXPECT_EQ(detail::pretokenize(example.input, PretokenizerKind::kQwen2), example.qwen2);
  }
  EXPECT_EQ(detail::char_kind(0x0301), detail::CharKind::kMark);  // Mn
  EXPECT_EQ(detail::char_kind(0x093e), detail::CharKind::kMark);  // Mc
  EXPECT_EQ(detail::char_kind(0x20dd), detail::CharKind::kMark);  // Me
}

TEST(PretokenizerQwen4, LoadsCompatibilityTokenizerWhenRootIsMissing) {
  ScopedTempDir dir;
  ASSERT_TRUE(write_tiny_qwen4_model(dir.path()).ok());
  const auto root = dir.path() / "tokenizer.json";
  const auto compat = dir.path() / "tokenizer-compat";
  std::filesystem::create_directory(compat);
  std::filesystem::rename(root, compat / "tokenizer.json");
  const auto tokenizer = Tokenizer::from_model_dir(dir.path());
  ASSERT_TRUE(tokenizer.ok()) << tokenizer.status();
  const auto ids = tokenizer->encode("a\u0301b", false);
  ASSERT_TRUE(ids.ok()) << ids.status();
  EXPECT_EQ(tokenizer->decode(*ids, false).value(), "a\u0301b");
  EXPECT_EQ(tokenizer->token_to_id("<|endoftext|>"), 319);

  // An existing root file takes precedence, including when its regex is unsupported.
  std::ifstream input(compat / "tokenizer.json");
  ASSERT_TRUE(input);
  auto source = nlohmann::json::parse(input);
  source["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] =
      str_cat(detail::kQwen4Pattern, " ");
  std::ofstream(root) << source.dump();
  EXPECT_EQ(Tokenizer::from_model_dir(dir.path()).status().code(), StatusCode::kUnimplemented);

  // Malformed root JSON must fail instead of falling back to tokenizer-compat.
  std::ofstream(root) << "{not valid json";
  EXPECT_EQ(Tokenizer::from_model_dir(dir.path()).status().code(), StatusCode::kDataLoss);

  // A dangling root symlink is a present directory entry and must not trigger fallback.
  std::filesystem::remove(root);
  std::filesystem::create_symlink("missing-target.json", root);
  EXPECT_EQ(Tokenizer::from_model_dir(dir.path()).status().code(), StatusCode::kNotFound);

  // An unreadable root entry (e.g. a directory, which fails even as root) must not fall back.
  std::filesystem::remove(root);
  std::filesystem::create_directory(root);
  EXPECT_EQ(Tokenizer::from_model_dir(dir.path()).status().code(), StatusCode::kIoError);
}

}  // namespace
}  // namespace ignis::test
