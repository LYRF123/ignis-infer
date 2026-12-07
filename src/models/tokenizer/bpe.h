#pragma once

#include <array>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "ignis/core/result.h"

namespace ignis::detail {

struct Bpe {
  struct Merge { size_t rank; int32_t id; };
  std::map<std::string, int32_t, std::less<>> vocab;
  std::unordered_map<uint64_t, Merge> merges;
  std::array<int32_t, 256> byte_ids{};
  bool ignore_merges = false;

  Status prepare_bytes();
  static uint64_t pair_key(int32_t left, int32_t right) noexcept;
  void encode(std::string_view raw, std::vector<int32_t>& output) const;
};

}  // namespace ignis::detail
