#include "ignis_cli/args.h"

#include <charconv>
#include <cmath>
#include <set>

namespace ignis {
namespace {

template <class T>
bool parse_int(std::string_view text, T& value) {
  if (text.empty()) return false;
  const auto end = text.data() + text.size();
  const auto parsed = std::from_chars(text.data(), end, value);
  return parsed.ec == std::errc{} && parsed.ptr == end;
}
bool parse_float(std::string_view text, float& value) {
  std::istringstream stream{std::string(text)};
  stream.imbue(std::locale::classic());
  stream >> std::noskipws >> value;
  return !stream.fail() && stream.eof() && std::isfinite(value);
}
Status read_prompt_ids(std::string_view text, std::vector<int32_t>& ids) {
  for (;;) {
    const auto comma = text.find(',');
    int32_t id;
    if (!parse_int(text.substr(0, comma), id) || id < 0) return invalid_argument("invalid --prompt-ids");
    ids.push_back(id);
    if (comma == std::string_view::npos) return {};
    text.remove_prefix(comma + 1);
  }
}

}  // namespace

Result<InspectOptions> parse_inspect_args(std::span<const std::string_view> argv) {
  InspectOptions opts;
  std::set<std::string_view> seen;
  for (size_t i = 0; i < argv.size(); ++i) {
    const auto key = argv[i];
    if (!seen.insert(key).second) return invalid_argument(str_cat("duplicate ", key));
    if (i + 1 == argv.size()) return invalid_argument(str_cat("missing value for ", key));
    const auto value = argv[++i];
    if (value.empty() || value.starts_with("--")) {
      return invalid_argument(str_cat("missing value for ", key));
    }
    if (key == "--model") opts.model_dir = value;
    else if (key == "--synthetic-dir") opts.synthetic_dir = value;
    else if (key == "--synthetic" && value == "qwen4") opts.synthetic = true;
    else return invalid_argument(str_cat("invalid inspect option ", key, " ", value));
  }
  if (opts.model_dir.empty() == !opts.synthetic) {
    return invalid_argument("provide exactly one of --model and --synthetic qwen4");
  }
  if (!opts.synthetic && !opts.synthetic_dir.empty()) {
    return invalid_argument("--synthetic-dir requires --synthetic qwen4");
  }
  return opts;
}

Result<CliOptions> parse_args(std::span<const std::string_view> argv) {
  CliOptions opts;
  opts.log_level = log_level();
  std::set<std::string_view> seen;
  for (size_t i = 0; i < argv.size(); ++i) {
    const auto key = argv[i];
    if (!seen.insert(key).second) return invalid_argument(str_cat("duplicate ", key));
    if (key == "--print-ids") {
      opts.print_ids = true;
      continue;
    }
    if (i + 1 == argv.size()) return invalid_argument(str_cat("missing value for ", key));
    const auto value = argv[++i];
    if (value.starts_with("--") && key != "--prompt") {
      return invalid_argument(str_cat("missing value for ", key));
    }
    auto& generation = opts.generation;
    auto& sampling = generation.sampling;
    bool valid = true;
    if (key == "--model") {
      opts.model_dir = value;
      valid = !value.empty();
    } else if (key == "--synthetic-dir") {
      opts.synthetic_dir = value;
      valid = !value.empty();
    } else if (key == "--synthetic") {
      if (value == "llama") opts.synthetic = TinyArch::kLlama;
      else if (value == "qwen2") opts.synthetic = TinyArch::kQwen2;
      else if (value == "qwen3") opts.synthetic = TinyArch::kQwen3;
      else if (value == "qwen4") opts.synthetic = TinyArch::kQwen4;
      else valid = false;
    } else if (key == "--prompt") {
      opts.prompt = std::string(value);
    } else if (key == "--prompt-ids") {
      IGNIS_RETURN_IF_ERROR(read_prompt_ids(value, opts.prompt_ids));
    } else if (key == "--max-new-tokens") {
      valid = parse_int(value, generation.max_new_tokens) && generation.max_new_tokens >= 0;
    } else if (key == "--temperature") {
      valid = parse_float(value, sampling.temperature) && sampling.temperature >= 0;
    } else if (key == "--top-k") {
      valid = parse_int(value, sampling.top_k) && sampling.top_k >= 0;
    } else if (key == "--top-p") {
      valid = parse_float(value, sampling.top_p) && sampling.top_p > 0 && sampling.top_p <= 1;
    } else if (key == "--seed") {
      valid = parse_int(value, sampling.seed);
    } else if (key == "--max-seq-len") {
      valid = parse_int(value, opts.limits.max_seq_len) && opts.limits.max_seq_len > 0;
    } else if (key == "--max-num-tokens") {
      valid = parse_int(value, opts.limits.max_num_tokens) && opts.limits.max_num_tokens > 0;
    } else if (key == "--threads") {
      valid = parse_int(value, opts.threads) && opts.threads > 0;
    } else if (key == "--block-size") {
      valid = parse_int(value, opts.block_size) && opts.block_size > 0;
    } else if (key == "--add-special-tokens") {
      valid = value == "0" || value == "1";
      opts.add_special_tokens = value == "1";
    } else if (key == "--log-level") {
      IGNIS_ASSIGN_OR_RETURN(opts.log_level, parse_log_level(value));
    } else {
      return invalid_argument(str_cat("unknown option ", key));
    }
    if (!valid) return invalid_argument(str_cat("invalid value for ", key));
  }
  if (opts.model_dir.empty() == !opts.synthetic.has_value()) {
    return invalid_argument("provide exactly one of --model and --synthetic");
  }
  if (!opts.synthetic && !opts.synthetic_dir.empty()) {
    return invalid_argument("--synthetic-dir requires --synthetic");
  }
  if (opts.prompt.has_value() == !opts.prompt_ids.empty()) {
    return invalid_argument("provide exactly one of --prompt and --prompt-ids");
  }
  return opts;
}

}  // namespace ignis
