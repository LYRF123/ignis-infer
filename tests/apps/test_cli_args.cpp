#include <gtest/gtest.h>

#include "ignis_cli/args.h"

namespace ignis {
namespace {

TEST(CliArgs, AcceptsModelOrSyntheticAndBothPromptRepresentations) {
  const std::string_view text[] = {"--synthetic", "qwen3", "--synthetic-dir", "/tmp/example",
      "--prompt", "hello world", "--max-new-tokens", "5", "--max-num-tokens", "3",
      "--temperature", "0.5", "--top-k", "7", "--top-p", "0.8", "--seed", "42",
      "--max-seq-len", "128", "--block-size", "4", "--add-special-tokens", "0",
      "--print-ids", "--log-level", "debug"};
  auto args = parse_args(text);
  ASSERT_TRUE(args.ok()) << args.status();
  EXPECT_EQ(args->synthetic, TinyArch::kQwen3);
  EXPECT_EQ(args->prompt, "hello world");
  EXPECT_EQ(args->generation.max_new_tokens, 5);
  EXPECT_EQ(args->limits.max_num_tokens, 3);
  EXPECT_EQ(args->generation.sampling.temperature, 0.5f);
  EXPECT_EQ(args->generation.sampling.top_k, 7);
  EXPECT_EQ(args->generation.sampling.top_p, 0.8f);
  EXPECT_EQ(args->generation.sampling.seed, 42u);
  EXPECT_EQ(args->limits.max_seq_len, 128);
  EXPECT_EQ(args->block_size, 4);
  EXPECT_FALSE(args->add_special_tokens);
  EXPECT_TRUE(args->print_ids);
  EXPECT_EQ(args->log_level, LogLevel::kDebug);
  const std::string_view ids[] = {"--model", "/weights", "--prompt-ids", "1,2,3"};
  args = parse_args(ids);
  ASSERT_TRUE(args.ok()) << args.status();
  EXPECT_EQ(args->prompt_ids, (std::vector<int32_t>{1, 2, 3}));
  const std::string_view qwen4[] = {"--synthetic", "qwen4", "--prompt", "x", "--threads", "4"};
  args = parse_args(qwen4);
  ASSERT_TRUE(args.ok()) << args.status();
  EXPECT_EQ(args->synthetic, TinyArch::kQwen4);
  EXPECT_EQ(args->threads, 4);
}

TEST(CliArgs, RejectsBadFlagsAndValues) {
  using Args = std::vector<std::string_view>;
  const Args cases[] = {
      {}, {"--prompt", "x"}, {"--model", "x"}, {"--model", "x", "--prompt"},
      {"--model", "x", "--synthetic", "llama", "--prompt", "x"},
      {"--model", "x", "--prompt", "x", "--prompt-ids", "1"},
      {"--model", "x", "--prompt", "x", "--synthetic-dir", "y"},
      {"--model", "x", "--prompt", "x", "--unknown", "1"},
      {"--model", "x", "--prompt", "x", "--prompt", "y"},
      {"--synthetic", "unknown", "--prompt", "x"},
      {"--model", "x", "--prompt-ids", "1,"}, {"--model", "x", "--prompt-ids", "-1"},
      {"--model", "x", "--prompt-ids", "2147483648"},
  };
  for (const auto& args : cases) EXPECT_EQ(parse_args(args).status().code(), StatusCode::kInvalidArgument);
  const std::pair<std::string_view, std::string_view> invalid_values[] = {
      {"--max-new-tokens", "-1"}, {"--temperature", "nan"}, {"--temperature", "inf"},
      {"--temperature", "-0.5"}, {"--top-k", "-1"}, {"--top-p", "0"}, {"--top-p", "1.1"},
      {"--seed", "-1"}, {"--seed", "18446744073709551616"}, {"--max-seq-len", "0"},
      {"--max-num-tokens", "-1"}, {"--block-size", "0"}, {"--add-special-tokens", "2"},
      {"--log-level", "verbose"}, {"--threads", "0"}, {"--threads", "-1"},
  };
  for (const auto& [flag, value] : invalid_values) {
    const std::string_view args[] = {"--model", "x", "--prompt", "x", flag, value};
    EXPECT_EQ(parse_args(args).status().code(), StatusCode::kInvalidArgument) << flag;
  }
}

}  // namespace
}  // namespace ignis
