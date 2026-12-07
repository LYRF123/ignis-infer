#include "models/tokenizer/pretokenizer.h"

#include "models/tokenizer/unicode.h"

namespace ignis::detail {
namespace {

struct Character {
  int32_t cp;
  CharKind kind;
  size_t offset;
};
bool newline(int32_t cp) { return cp == '\r' || cp == '\n'; }
int32_t fold(int32_t cp) {
  if (cp >= 'A' && cp <= 'Z') return cp + 32;
  return cp == 0x17f ? 's' : cp;
}
size_t end_of_piece(const std::vector<Character>& chars, size_t i, size_t n, int max_digits) {
  const auto& c = chars[i];
  const auto& next = chars[i + 1];
  if (c.cp == '\'') {
    const auto a = fold(next.cp);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
    if (i + 2 < n) {
      const auto b = fold(chars[i + 2].cp);
      if (((a == 'r' || a == 'v') && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
    }
  }
  if (c.kind == CharKind::kLetter || (c.kind != CharKind::kNumber && !newline(c.cp) &&
                                    next.kind == CharKind::kLetter)) {
    size_t j = i + 1;
    while (j < n && chars[j].kind == CharKind::kLetter) ++j;
    return j;
  }
  if (c.kind == CharKind::kNumber) {
    size_t j = i + 1;
    while (j < n && j - i < static_cast<size_t>(max_digits) && chars[j].kind == CharKind::kNumber) ++j;
    return j;
  }
  size_t j = c.cp == ' ' ? i + 1 : i;
  if (j < n && chars[j].kind == CharKind::kOther) {
    do { ++j; } while (j < n && chars[j].kind == CharKind::kOther);
    while (j < n && newline(chars[j].cp)) ++j;
    return j;
  }
  size_t last_newline_end = i;
  j = i;
  while (j < n && chars[j].kind == CharKind::kSpace) {
    if (newline(chars[j++].cp)) last_newline_end = j;
  }
  if (last_newline_end > i) return last_newline_end;
  if (j != n && j - i >= 2) return j - 1;
  return j;
}
}  // namespace

std::vector<std::string_view> pretokenize(std::string_view text, int max_digits) {
  std::vector<Character> chars;
  for (size_t offset = 0; offset < text.size();) {
    const auto unit = next_utf8(text.substr(offset));
    chars.push_back({unit.codepoint, char_kind(unit.codepoint), offset});
    offset += unit.bytes;
  }
  const auto n = chars.size();
  chars.push_back({-1, CharKind::kOther, text.size()});
  std::vector<std::string_view> pieces;
  for (size_t i = 0; i < n;) {
    const auto end = end_of_piece(chars, i, n, max_digits);
    pieces.push_back(text.substr(chars[i].offset, chars[end].offset - chars[i].offset));
    i = end;
  }
  return pieces;
}

}  // namespace ignis::detail
