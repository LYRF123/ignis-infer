#include "ignis/models/tokenizer.h"

#include "models/loader/json_util.h"
#include "models/tokenizer/byte_level.h"
#include "models/tokenizer/pretokenizer.h"
#include "models/tokenizer/tokenizer_json.h"
#include "models/tokenizer/unicode.h"

namespace ignis {

struct Tokenizer::Impl { detail::TokenizerData data; };

Tokenizer::Tokenizer(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;
Tokenizer::~Tokenizer() = default;

Result<Tokenizer> Tokenizer::from_model_dir(const std::filesystem::path& model_dir) {
  const auto root_path = model_dir / "tokenizer.json";
  std::error_code ec;
  const auto status = std::filesystem::symlink_status(root_path, ec);
  if (ec && ec != std::errc::no_such_file_or_directory && ec != std::errc::not_a_directory) {
    return io_error(str_cat(root_path.string(), ": ", ec.message()));
  }
  if (status.type() != std::filesystem::file_type::not_found) {
    return from_file(root_path);
  }
  return from_file(model_dir / "tokenizer-compat" / "tokenizer.json");
}

Result<Tokenizer> Tokenizer::from_file(const std::filesystem::path& tokenizer_json) {
  IGNIS_ASSIGN_OR_RETURN(auto source, detail::read_text(tokenizer_json));
  auto result = from_json_string(source);
  if (!result.ok()) return result.status().with_context(tokenizer_json.string());
  return result;
}
Result<Tokenizer> Tokenizer::from_json_string(std::string_view json) {
  IGNIS_ASSIGN_OR_RETURN(auto data, detail::parse_tokenizer_json(json));
  return Tokenizer(std::make_unique<Impl>(Impl{std::move(data)}));
}

Result<std::vector<int32_t>> Tokenizer::encode(std::string_view text, bool add_special_tokens) const {
  using namespace detail;
  if (!valid_utf8(text)) return invalid_argument("tokenizer input is not valid UTF-8");
  const auto& data = impl_->data;
  std::vector<int32_t> ids;
  const auto encode_segment = [&](std::string_view segment) -> Status {
    std::string normalized;
    if (data.nfc) {
      IGNIS_ASSIGN_OR_RETURN(normalized, normalize_nfc(segment));
      segment = normalized;
    }
    for (const auto piece : pretokenize(segment, data.pretokenizer)) data.bpe.encode(piece, ids);
    return {};
  };
  size_t start = 0;
  for (size_t cursor = 0; cursor < text.size();) {
    const auto suffix = text.substr(cursor);
    const auto match = data.added.match(suffix);
    if (!match) {
      cursor += next_utf8(suffix).bytes;
      continue;
    }
    IGNIS_RETURN_IF_ERROR(encode_segment(text.substr(start, cursor - start)));
    ids.push_back(match->id);
    cursor += match->length;
    start = cursor;
  }
  IGNIS_RETURN_IF_ERROR(encode_segment(text.substr(start)));
  if (!add_special_tokens || (data.single_template.size() == 1 && data.single_template[0] == -1)) {
    return ids;
  }
  std::vector<int32_t> processed;
  for (const auto id : data.single_template) {
    if (id < 0) processed.insert(processed.end(), ids.begin(), ids.end());
    else processed.push_back(id);
  }
  return processed;
}
Status Tokenizer::append_bytes(int32_t id, bool skip_special_tokens, std::string& bytes) const {
  const auto& entries = impl_->data.entries;
  const auto item = entries.find(id);
  if (item == entries.end()) return out_of_range(str_cat("unknown token id ", id));
  if (!skip_special_tokens || !item->second.special) {
    detail::append_decoded_bytes(item->second.text, bytes);
  }
  return {};
}
Result<std::string> Tokenizer::decode(std::span<const int32_t> ids, bool skip_special_tokens) const {
  std::string bytes;
  for (const auto id : ids) IGNIS_RETURN_IF_ERROR(append_bytes(id, skip_special_tokens, bytes));
  size_t consumed;
  return detail::lossy_utf8(bytes, false, consumed);
}
int32_t Tokenizer::vocab_size() const noexcept { return impl_->data.vocab_size; }
std::optional<int32_t> Tokenizer::token_to_id(std::string_view token) const {
  const auto& data = impl_->data;
  const auto added = data.added_ids.find(token);
  if (added != data.added_ids.end()) return added->second;
  const auto base = data.bpe.vocab.find(token);
  if (base == data.bpe.vocab.end()) return std::nullopt;
  return base->second;
}
Result<std::string> Tokenizer::id_to_token(int32_t id) const {
  const auto& entries = impl_->data.entries;
  const auto entry = entries.find(id);
  if (entry == entries.end()) return out_of_range(str_cat("unknown token id ", id));
  return entry->second.text;
}
bool Tokenizer::is_special(int32_t id) const noexcept {
  const auto& entries = impl_->data.entries;
  const auto entry = entries.find(id);
  return entry != entries.end() && entry->second.special;
}

}  // namespace ignis
