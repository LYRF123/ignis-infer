#pragma once

#include "ignis/core/tensor_view.h"
#include "ignis/models/qwen4_config.h"

namespace ignis::detail {

inline constexpr uint64_t kSplitMix64Step = 0x9e3779b97f4a7c15ULL;
inline uint64_t splitmix64(uint64_t word) noexcept {
  word += kSplitMix64Step;
  word = (word ^ (word >> 30)) * 0xbf58476d1ce4e5b9ULL;
  word = (word ^ (word >> 27)) * 0x94d049bb133111ebULL;
  return word ^ (word >> 31);
}

struct PleTables {
  std::vector<int64_t> multipliers, vocab_sizes, offsets;
  int64_t padded_rows = 0, rows_per_shard = 0;
};

Result<PleTables> compute_ple_tables(const Qwen4TextConfig& cfg, int32_t ple_index);
Status verify_ple_buffer(std::string_view name, const TensorView& view,
                         std::span<const int64_t> expected);

}  // namespace ignis::detail
