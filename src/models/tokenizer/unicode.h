#pragma once

#include "ignis/core/result.h"

namespace ignis::detail {

enum class CharKind { kLetter, kNumber, kSpace, kOther, kMark };
struct Utf8Unit {
  int32_t codepoint = -1;
  size_t bytes = 0;
  bool incomplete = false;
};

Utf8Unit next_utf8(std::string_view text) noexcept;
bool valid_utf8(std::string_view text) noexcept;
CharKind char_kind(int32_t cp) noexcept;
void append_utf8(std::string& text, int32_t cp);
Result<std::string> normalize_nfc(std::string_view text);
std::string lossy_utf8(std::string_view bytes, bool keep_incomplete, size_t& consumed);

}  // namespace ignis::detail
