#include "ignis_cli/args.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>

#include "ignis/backend/cpu_ref_backend.h"
#include "ignis/models/llama_family.h"
#include "ignis/models/tokenizer.h"

namespace {
using namespace ignis;

Status run(CliOptions options) {
  struct Temporary {
    std::filesystem::path dir;
    ~Temporary() {
      if (dir.empty()) return;
      std::error_code ignored;
      std::filesystem::remove_all(dir, ignored);
    }
  } temporary;
  if (options.synthetic) {
    if (options.synthetic_dir.empty()) {
      char pattern[] = "/tmp/ignis-synth-XXXXXX";
      const char* dir = ::mkdtemp(pattern);
      if (!dir) return io_error("cannot create temporary synthetic model directory");
      temporary.dir = dir;
      options.synthetic_dir = temporary.dir;
    }
    IGNIS_RETURN_IF_ERROR(write_tiny_model(options.synthetic_dir, {*options.synthetic}));
    options.model_dir = options.synthetic_dir;
    options.limits.max_seq_len = std::min(options.limits.max_seq_len, int32_t{256});
  }
  auto backend = make_cpu_ref_backend();
  IGNIS_ASSIGN_OR_RETURN(auto model, LlamaFamilyModel::load_from_dir(options.model_dir, *backend, options.limits));
  IGNIS_ASSIGN_OR_RETURN(auto tokenizer, Tokenizer::from_file(options.model_dir / "tokenizer.json"));
  if (options.prompt) {
    IGNIS_ASSIGN_OR_RETURN(options.prompt_ids, tokenizer.encode(*options.prompt, options.add_special_tokens));
  }
  IGNIS_ASSIGN_OR_RETURN(auto generator, Generator::create(*model, *backend, options.block_size));
  StreamDecoder decoder(tokenizer, true);
  Status stream_status;
  const auto on_token = [&](int32_t id) {
    if (!stream_status.ok()) return;
    if (id >= tokenizer.vocab_size() && id < model->config().vocab_size) return;
    auto part = decoder.push(id);
    if (!part.ok()) {
      stream_status = std::move(part).status();
      return;
    }
    std::cout << *part << std::flush;
  };
  IGNIS_ASSIGN_OR_RETURN(auto result, generator.generate(options.prompt_ids, options.generation, on_token));
  IGNIS_RETURN_IF_ERROR(stream_status);
  std::cout << decoder.flush() << std::flush;
  if (!std::cout) return io_error("could not write generated text");
  if (options.print_ids) {
    std::cerr << "output_ids=";
    for (size_t i = 0; i < result.output_ids.size(); ++i) {
      if (i) std::cerr << ',';
      std::cerr << result.output_ids[i];
    }
    std::cerr << '\n';
  }
  const auto per_second = result.decode_ms > 0 ? result.output_ids.size() * 1000.0 / result.decode_ms : 0.0;
  std::cerr << "prompt_tokens=" << result.prompt_tokens << " new_tokens=" << result.output_ids.size()
            << " finish=" << result.finish_reason << " prefill_ms=" << result.prefill_ms
            << " decode_tok_s=" << per_second << '\n';
  return {};
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string_view> args;
  for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);
  auto options = ignis::parse_args(args);
  if (!options.ok()) {
    std::cerr << options.status() << '\n' << ignis::kCliUsage << '\n';
    return 2;
  }
  ignis::set_log_level(options->log_level);
  const auto status = run(std::move(options).value());
  if (!status.ok()) {
    std::cerr << status << '\n';
    return 1;
  }
  return 0;
}
