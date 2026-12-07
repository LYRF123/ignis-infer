#include "models/tokenizer/byte_level.h"

#include "models/tokenizer/unicode.h"

namespace ignis::detail {
namespace {
constexpr auto kReverse = [] {
  std::array<int16_t, 324> table{};
  table.fill(-1);
  for (size_t i = 0; i < kByteCodepoints.size(); ++i) {
    table[kByteCodepoints[i]] = static_cast<int16_t>(i);
  }
  return table;
}();
}  // namespace

std::string byte_encode(std::string_view bytes) {
  std::string token;
  for (unsigned char b : bytes) append_utf8(token, kByteCodepoints[b]);
  return token;
}

void append_decoded_bytes(std::string_view token, std::string& output) {
  const size_t start = output.size();
  auto remaining = token;
  while (!remaining.empty()) {
    const auto unit = next_utf8(remaining);
    if (unit.codepoint >= 0 && static_cast<size_t>(unit.codepoint) < kReverse.size() &&
        kReverse[unit.codepoint] >= 0) {
      output += static_cast<char>(kReverse[unit.codepoint]);
    } else {
      output.resize(start);
      output.append(token);
      return;
    }
    remaining.remove_prefix(unit.bytes);
  }
}

}  // namespace ignis::detail
