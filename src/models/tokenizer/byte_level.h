#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace ignis::detail {

inline constexpr auto kByteCodepoints = [] {
  std::array<int32_t, 256> table{};
  int32_t remapped = 256;
  for (int i = 0; i < 256; ++i) {
    const bool direct = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174;
    table[i] = direct ? i : remapped++;
  }
  return table;
}();

std::string byte_encode(std::string_view bytes);
void append_decoded_bytes(std::string_view token, std::string& output);

}  // namespace ignis::detail
