#pragma once

#include <optional>

#include "models/tokenizer/added_vocab.h"
#include "models/tokenizer/bpe.h"
#include "models/tokenizer/pretokenizer.h"

namespace ignis::detail {

struct TokenizerData {
  struct Entry { std::string text; bool special = false; };
  Bpe bpe;
  AddedVocab added;
  std::map<std::string, int32_t, std::less<>> added_ids;
  std::unordered_map<int32_t, Entry> entries;
  std::vector<int32_t> single_template;  // -1 represents the encoded input sequence.
  int32_t vocab_size = 0;
  PretokenizerKind pretokenizer = PretokenizerKind::kQwen2;
  bool nfc = false;
};

Result<TokenizerData> parse_tokenizer_json(std::string_view source);

}  // namespace ignis::detail
