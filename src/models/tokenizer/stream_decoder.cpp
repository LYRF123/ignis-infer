#include "ignis/models/tokenizer.h"

#include "models/tokenizer/unicode.h"

namespace ignis {

StreamDecoder::StreamDecoder(const Tokenizer& tok, bool skip_special_tokens)
    : tokenizer_(tok), skip_special_tokens_(skip_special_tokens) {}

Result<std::string> StreamDecoder::push(int32_t id) {
  IGNIS_RETURN_IF_ERROR(tokenizer_.append_bytes(id, skip_special_tokens_, pending_));
  size_t consumed;
  auto text = detail::lossy_utf8(pending_, true, consumed);
  pending_.erase(0, consumed);
  return text;
}
std::string StreamDecoder::flush() {
  size_t consumed;
  auto text = detail::lossy_utf8(pending_, false, consumed);
  pending_.clear();
  return text;
}

}  // namespace ignis
