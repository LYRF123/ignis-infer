#include "models/tokenizer/unicode.h"

#include <cstdlib>
#include <memory>

#include <utf8proc.h>

namespace ignis::detail {

Utf8Unit next_utf8(std::string_view text) noexcept {
  if (text.empty()) return {};
  const auto first = static_cast<uint8_t>(text[0]);
  if (first <= 0x7f) return {first, 1, false};
  size_t length;
  int32_t cp;
  if (first >= 0xc2 && first <= 0xdf) {
    length = 2;
    cp = first & 0x1f;
  } else if (first >= 0xe0 && first <= 0xef) {
    length = 3;
    cp = first & 0x0f;
  } else if (first >= 0xf0 && first <= 0xf4) {
    length = 4;
    cp = first & 0x07;
  } else {
    return {-1, 1, false};
  }
  for (size_t i = 1; i < length; ++i) {
    if (i == text.size()) return {-1, i, true};
    const auto byte = static_cast<uint8_t>(text[i]);
    if (byte < 0x80 || byte > 0xbf ||
        (i == 1 && ((first == 0xe0 && byte < 0xa0) || (first == 0xed && byte >= 0xa0) ||
                    (first == 0xf0 && byte < 0x90) || (first == 0xf4 && byte >= 0x90)))) {
      return {-1, i, false};
    }
    cp = (cp << 6) | (byte & 0x3f);
  }
  return {cp, length, false};
}

bool valid_utf8(std::string_view text) noexcept {
  while (!text.empty()) {
    const auto unit = next_utf8(text);
    if (unit.codepoint < 0) return false;
    text.remove_prefix(unit.bytes);
  }
  return true;
}

CharKind char_kind(int32_t cp) noexcept {
  const auto category = utf8proc_category(cp);
  if (category >= UTF8PROC_CATEGORY_LU && category <= UTF8PROC_CATEGORY_LO) return CharKind::kLetter;
  if (category >= UTF8PROC_CATEGORY_MN && category <= UTF8PROC_CATEGORY_ME) return CharKind::kMark;
  if (category >= UTF8PROC_CATEGORY_ND && category <= UTF8PROC_CATEGORY_NO) return CharKind::kNumber;
  if ((cp >= 9 && cp <= 13) || cp == 0x20 || cp == 0x85 || cp == 0xa0 || cp == 0x1680 ||
      (cp >= 0x2000 && cp <= 0x200a) || cp == 0x2028 || cp == 0x2029 || cp == 0x202f ||
      cp == 0x205f || cp == 0x3000) {
    return CharKind::kSpace;
  }
  return CharKind::kOther;
}

void append_utf8(std::string& text, int32_t cp) {
  utf8proc_uint8_t bytes[4];
  const auto length = utf8proc_encode_char(cp, bytes);
  text.append(reinterpret_cast<const char*>(bytes), static_cast<size_t>(length));
}

Result<std::string> normalize_nfc(std::string_view text) {
  if (text.empty()) return std::string();
  if (text.size() > static_cast<size_t>(PTRDIFF_MAX)) return resource_exhausted("NFC input too large");
  utf8proc_uint8_t* buffer = nullptr;
  const auto length = utf8proc_map(reinterpret_cast<const utf8proc_uint8_t*>(text.data()),
      static_cast<utf8proc_ssize_t>(text.size()), &buffer,
      static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPOSE));
  const std::unique_ptr<utf8proc_uint8_t, decltype(&std::free)> owner(buffer, std::free);
  if (length == UTF8PROC_ERROR_NOMEM || length == UTF8PROC_ERROR_OVERFLOW) {
    return resource_exhausted(utf8proc_errmsg(length));
  }
  if (length < 0) return invalid_argument(utf8proc_errmsg(length));
  return std::string(reinterpret_cast<const char*>(buffer), static_cast<size_t>(length));
}

std::string lossy_utf8(std::string_view bytes, bool keep_incomplete, size_t& consumed) {
  std::string result;
  consumed = 0;
  while (consumed < bytes.size()) {
    const auto rest = bytes.substr(consumed);
    const auto unit = next_utf8(rest);
    if (keep_incomplete && unit.incomplete) break;
    if (unit.codepoint >= 0) result.append(rest.substr(0, unit.bytes));
    else result.append("\xef\xbf\xbd");
    consumed += unit.bytes;
  }
  return result;
}

}  // namespace ignis::detail
