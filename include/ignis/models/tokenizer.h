#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>
#include "ignis/core/result.h"

namespace ignis {

class Tokenizer {                          // pimpl; move-only; const methods thread-safe
 public:
  static Result<Tokenizer> from_model_dir(const std::filesystem::path& model_dir);
  static Result<Tokenizer> from_file(const std::filesystem::path& tokenizer_json);
  static Result<Tokenizer> from_json_string(std::string_view json);
  Result<std::vector<int32_t>> encode(std::string_view text, bool add_special_tokens) const; // invalid UTF-8 → kInvalidArgument
  Result<std::string> decode(std::span<const int32_t> ids, bool skip_special_tokens) const; // unknown id → kOutOfRange
  int32_t vocab_size() const noexcept;     // max id + 1 over vocab ∪ added
  std::optional<int32_t> token_to_id(std::string_view token) const;
  Result<std::string> id_to_token(int32_t id) const;
  bool is_special(int32_t id) const noexcept;
  ~Tokenizer(); Tokenizer(Tokenizer&&) noexcept; Tokenizer& operator=(Tokenizer&&) noexcept;
 private:
  friend class StreamDecoder;
  struct Impl;
  explicit Tokenizer(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
  Status append_bytes(int32_t id, bool skip_special_tokens, std::string& bytes) const;
};
class StreamDecoder {
 public:
  StreamDecoder(const Tokenizer& tok, bool skip_special_tokens);
  Result<std::string> push(int32_t id);   // emits lossy text for all bytes except a trailing
                                          // incomplete-but-still-valid UTF-8 prefix (≤3 bytes)
  std::string flush();                    // lossy-convert remainder
 private:
  const Tokenizer& tokenizer_;
  bool skip_special_tokens_;
  std::string pending_;
};

}  // namespace ignis
