#include "ignis_cli/args.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#endif

#include <nlohmann/json.hpp>

#include "ignis/backend/cpu_ref_backend.h"
#include "ignis/models/model_factory.h"
#include "ignis/models/qwen4_weights.h"
#include "ignis/models/tokenizer.h"

namespace {
using namespace ignis;

struct Temporary {
  std::filesystem::path dir;
  ~Temporary() {
    if (dir.empty()) return;
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
  }
  Status create() {
    char pattern[] = "/tmp/ignis-synth-XXXXXX";
    const char* path = ::mkdtemp(pattern);
    if (!path) return io_error("cannot create temporary synthetic model directory");
    dir = path;
    return {};
  }
};

Status inspect(InspectOptions options) {
  Temporary temporary;
  if (options.synthetic) {
    if (options.synthetic_dir.empty()) {
      IGNIS_RETURN_IF_ERROR(temporary.create());
      options.synthetic_dir = temporary.dir;
    }
    IGNIS_RETURN_IF_ERROR(write_tiny_qwen4_model(options.synthetic_dir));
    options.model_dir = options.synthetic_dir;
  }

  IGNIS_ASSIGN_OR_RETURN(const auto cfg, Qwen4Config::from_file(options.model_dir / "config.json"));
  IGNIS_ASSIGN_OR_RETURN(auto store, WeightStore::open_dir(options.model_dir, kQwen4WeightFilter));
  IGNIS_ASSIGN_OR_RETURN(const auto weights, Qwen4Weights::bind(cfg, std::move(store)));
  const auto& t = cfg.text;
  const auto& report = weights.report;
  nlohmann::json bytes = nlohmann::json::object();
  uint64_t total = 0;
  for (size_t i = 0; i < report.bytes.size(); ++i) {
    bytes[std::string(kQwen4ByteCategoryNames[i])] = report.bytes[i];
    total += report.bytes[i];
  }
  auto tables = nlohmann::json::array();
  for (const auto id : t.ple_layer_ids) {
    const auto& table = weights.layers[static_cast<size_t>(id - 1)].ple->table;
    tables.push_back({{"layer_id", id}, {"shards", table.shards.size()}, {"rows", table.num_rows},
                      {"rows_per_shard", table.rows_per_shard}, {"dim", table.dim},
                      {"scale", table.scale}});
  }
  const nlohmann::json output = {
      {"model_type", cfg.model_type}, {"has_vision_config", cfg.has_vision_config},
      {"vocab_size", t.vocab_size}, {"hidden_size", t.hidden_size}, {"layers", t.num_hidden_layers},
      {"linear_layers", t.count(Qwen4LayerKind::kLinearAttention)},
      {"indexed_layers", t.count(Qwen4LayerKind::kIndexedAttention)},
      {"num_experts", t.num_experts}, {"num_experts_per_tok", t.num_experts_per_tok},
      {"weight_block_size", {cfg.quant.block_n, cfg.quant.block_k}},
      {"ple_tables", std::move(tables)}, {"bound", report.bound},
      {"skipped_vision", report.skipped_vision}, {"skipped_mtp", report.skipped_mtp},
      {"aligned_copies", weights.store->num_aligned_copies()},
      {"bytes", std::move(bytes)}, {"total_bytes", total}};
  std::cout << output.dump(2) << '\n';
  return std::cout ? Status() : io_error("could not write inspection JSON");
}

int32_t default_threads() {
#if defined(__linux__)
  cpu_set_t cpus;
  CPU_ZERO(&cpus);
  if (::sched_getaffinity(0, sizeof(cpus), &cpus) == 0) return std::clamp(CPU_COUNT(&cpus), 1, 16);
#endif
  return static_cast<int32_t>(std::clamp(::sysconf(_SC_NPROCESSORS_ONLN), 1L, 16L));
}

Status run(CliOptions options) {
  Temporary temporary;
  if (options.synthetic) {
    if (options.synthetic_dir.empty()) {
      IGNIS_RETURN_IF_ERROR(temporary.create());
      options.synthetic_dir = temporary.dir;
    }
    IGNIS_RETURN_IF_ERROR(write_tiny_model(options.synthetic_dir, {*options.synthetic}));
    options.model_dir = options.synthetic_dir;
    options.limits.max_seq_len = std::min(options.limits.max_seq_len, int32_t{256});
  }
  auto backend = make_cpu_ref_backend({options.threads ? options.threads : default_threads()});
  IGNIS_ASSIGN_OR_RETURN(auto model, load_causal_lm(options.model_dir, *backend, options.limits));
  IGNIS_ASSIGN_OR_RETURN(auto tokenizer, Tokenizer::from_model_dir(options.model_dir));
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
  if (!args.empty() && args.front() == "inspect") {
    auto options = ignis::parse_inspect_args(std::span(args).subspan(1));
    if (!options.ok()) {
      std::cerr << options.status() << '\n' << ignis::kCliUsage << '\n';
      return 2;
    }
    const auto status = inspect(std::move(options).value());
    if (status.ok()) return 0;
    std::cerr << status << '\n';
    return 1;
  }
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
