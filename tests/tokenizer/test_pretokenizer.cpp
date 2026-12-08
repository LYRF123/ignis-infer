#include <gtest/gtest.h>

#include "models/tokenizer/pretokenizer.h"

namespace ignis::test {
namespace {

TEST(Pretokenizer, OrderedRulesAndWhitespaceBacktracking) {
  struct Example { std::string_view text; std::vector<std::string_view> expected; };
  const Example cases[] = {
    {"Hello world", {"Hello", " world"}}, {"I'm here", {"I", "'m", " here"}},
    {"  hello", {" ", " hello"}}, {"x  \n  y", {"x", "  \n", " ", " y"}},
    {"a\r\nb", {"a", "\r\n", "b"}}, {"a  ", {"a", "  "}},
    {"hello!!!\n", {"hello", "!!!\n"}}, {"don't", {"don", "'t"}}, {"'S", {"'S"}},
    {"'ſx", {"'ſ", "x"}}, {"你好世界", {"你好世界"}}, {" 🙂🙂x", {" 🙂🙂", "x"}},
    {"\tfoo", {"\tfoo"}}, {" 123", {" ", "1", "2", "3"}},
    {"12345", {"1", "2", "3", "4", "5"}}, {"１２٣", {"１", "２", "٣"}},
    {"x\u200by", {"x", "\u200by"}}, {"a \r \n  ", {"a", " \r \n", "  "}},
  };
  for (const auto& example : cases) {
    EXPECT_EQ(detail::pretokenize(example.text, detail::PretokenizerKind::kQwen2), example.expected) << example.text;
  }
  EXPECT_EQ(detail::pretokenize("12345", detail::PretokenizerKind::kLlama3), (std::vector<std::string_view>{"123", "45"}));
}

}  // namespace
}  // namespace ignis::test
