#include "models/qwen4/ple_tables.h"

#include <algorithm>

#include "models/quant/block_fp8.h"

namespace ignis::detail {
namespace {

bool is_prime(int64_t candidate) {
  if (candidate < 2) return false;
  if (candidate % 2 == 0) return candidate == 2;
  for (int64_t divisor = 3; divisor <= candidate / divisor; divisor += 2) {
    if (candidate % divisor == 0) return false;
  }
  return true;
}

}  // namespace

// transformers cff9901 modeling_qwen4_moe.py L757–793.
Result<PleTables> compute_ple_tables(const Qwen4TextConfig& cfg, int32_t ple_index) {
  IGNIS_RETURN_IF_ERROR(cfg.validate());
  if (ple_index < 0 || static_cast<size_t>(ple_index) >= cfg.ple_layer_ids.size()) {
    return out_of_range("invalid PLE layer index");
  }
  PleTables tables;
  const uint64_t bound = std::max<int64_t>(1, (INT64_MAX / cfg.vocab_size) / 2);
  uint64_t state = cfg.seed + 10007ULL * static_cast<uint64_t>(ple_index);
  for (int64_t i = 0; i < cfg.ngram_size; ++i) {
    state += kSplitMix64Step;  // Upstream advances the input before splitmix64 advances it again.
    tables.multipliers.push_back(static_cast<int64_t>(2 * (splitmix64(state) % bound) + 1));
  }

  const int64_t heads = cfg.ngram_heads();
  const int64_t skip = heads * ple_index;
  int64_t candidate = cfg.ngram_vocab_size_base - 1;
  int64_t rows = 0;
  for (int64_t i = 0; i < skip + heads; ++i) {
    do {
      if (candidate == INT64_MAX) return invalid_argument("PLE prime search overflow");
      ++candidate;
    } while (!is_prime(candidate));
    if (i < skip) continue;
    if (candidate > INT64_MAX - rows) return invalid_argument("PLE row count overflow");
    tables.offsets.push_back(rows);
    tables.vocab_sizes.push_back(candidate);
    rows += candidate;
  }

  const int64_t divisor = cfg.make_ngram_vocab_size_divisible_by;
  const int64_t blocks = ceil_div(rows, divisor);
  if (blocks > INT64_MAX / divisor) return invalid_argument("padded PLE row count overflows");
  tables.padded_rows = blocks * divisor;
  if (tables.padded_rows % cfg.split_ngram_parts) {
    return invalid_argument("padded PLE rows must divide evenly into shards");
  }
  tables.rows_per_shard = tables.padded_rows / cfg.split_ngram_parts;
  return tables;
}

Status verify_ple_buffer(std::string_view name, const TensorView& view,
                         std::span<const int64_t> expected) {
  if (!view.defined() || view.dtype() != DType::kI64 || view.rank() != 1 || !view.is_contiguous() ||
      view.device() != Device::cpu() || static_cast<uint64_t>(view.dim(0)) != expected.size()) {
    return invalid_argument(str_cat(name, ": expected I64 [", expected.size(), "]"));
  }
  const auto* observed = view.data_as<int64_t>();
  for (size_t i = 0; i < expected.size(); ++i) {
    if (observed[i] != expected[i]) {
      return data_loss(str_cat(name, "[", i, "]: expected ", expected[i], ", got ", observed[i]));
    }
  }
  return {};
}

}  // namespace ignis::detail
