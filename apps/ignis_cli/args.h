#pragma once

#include <optional>
#include <span>

#include "ignis/core/logging.h"
#include "ignis/models/synthetic.h"
#include "ignis/runtime/generator.h"

namespace ignis {

struct CliOptions {
  std::filesystem::path model_dir, synthetic_dir;
  std::optional<TinyArch> synthetic;
  std::optional<std::string> prompt;
  std::vector<int32_t> prompt_ids;
  GenerationOptions generation;
  RuntimeLimits limits;
  int32_t block_size = 16;
  int32_t threads = 0;  // Automatic affinity-based default.
  bool add_special_tokens = true;
  bool print_ids = false;
  LogLevel log_level = LogLevel::kInfo;
};

struct InspectOptions {
  std::filesystem::path model_dir, synthetic_dir;
  bool synthetic = false;
};

Result<InspectOptions> parse_inspect_args(std::span<const std::string_view> argv);
Result<CliOptions> parse_args(std::span<const std::string_view> argv);
inline constexpr std::string_view kCliUsage =
    "Usage: ignis_cli inspect (--model DIR | --synthetic qwen4 [--synthetic-dir DIR])\n"
    "       ignis_cli (--model DIR | --synthetic {llama|qwen2|qwen3|qwen4} [--synthetic-dir DIR])\n"
    "                 (--prompt TEXT | --prompt-ids 1,2,3)\n"
    "                 [--max-new-tokens 32] [--temperature 0] [--top-k 0] [--top-p 1] [--seed 0]\n"
    "                 [--max-seq-len 2048] [--max-num-tokens 512] [--block-size 16] [--threads N]\n"
    "                 [--add-special-tokens 1] [--print-ids] [--log-level info]";

}  // namespace ignis
