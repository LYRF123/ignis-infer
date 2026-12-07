#include "models/tokenizer/tokenizer_json.h"

#include <algorithm>

#include "models/loader/json_util.h"
#include "models/tokenizer/pretokenizer.h"

namespace ignis::detail {
namespace {
using nlohmann::json;

Status fields(const json& value, std::string_view path,
              std::initializer_list<std::string_view> allowed) {
  if (!value.is_object()) return data_loss(str_cat(path, ": expected object"));
  for (const auto& entry : value.items()) {
    if (std::find(allowed.begin(), allowed.end(), entry.key()) == allowed.end()) {
      return unimplemented(str_cat(path, ".", entry.key()));
    }
  }
  return {};
}
const json& field(const json& object, const char* name) {
  static const json missing;
  if (!object.is_object()) return missing;
  const auto it = object.find(name);
  return it == object.end() ? missing : *it;
}
Status equals(const json& object, const char* key, const json& expected, std::string_view path) {
  if (field(object, key) != expected) return unimplemented(str_cat(path, ".", key));
  return {};
}
Result<int32_t> read_id(const json& value, std::string_view path) {
  int64_t id;
  if (!json_i64(value, id) || id < 0 || id >= INT32_MAX) {
    return data_loss(str_cat(path, ": invalid token id"));
  }
  return static_cast<int32_t>(id);
}
Status add_entry(TokenizerData& data, int32_t id, const std::string& token, bool special) {
  const auto [entry, inserted] = data.entries.emplace(id, TokenizerData::Entry{token, special});
  if (!inserted && entry->second.text != token) return data_loss("duplicate tokenizer id");
  entry->second.special |= special;
  data.vocab_size = std::max(data.vocab_size, id + 1);
  return {};
}
Status read_byte_level(const json& value, std::string_view path) {
  IGNIS_RETURN_IF_ERROR(fields(value, path, {"type", "add_prefix_space", "use_regex", "trim_offsets"}));
  IGNIS_RETURN_IF_ERROR(equals(value, "type", "ByteLevel", path));
  for (const auto* key : {"add_prefix_space", "use_regex", "trim_offsets"}) {
    if (value.contains(key) && !value[key].is_boolean()) {
      return data_loss(str_cat(path, ".", key, ": expected boolean"));
    }
  }
  return {};
}
Status read_pre(const json& value, TokenizerData& data) {
  constexpr auto path = "pre_tokenizer";
  IGNIS_RETURN_IF_ERROR(fields(value, path, {"type", "pretokenizers"}));
  IGNIS_RETURN_IF_ERROR(equals(value, "type", "Sequence", path));
  const auto& sequence = field(value, "pretokenizers");
  if (!sequence.is_array() || sequence.size() != 2) return unimplemented("pre_tokenizer.pretokenizers");
  const auto& split = sequence[0];
  constexpr auto split_path = "pre_tokenizer.pretokenizers[0]";
  IGNIS_RETURN_IF_ERROR(fields(split, split_path, {"type", "pattern", "behavior", "invert"}));
  IGNIS_RETURN_IF_ERROR(equals(split, "type", "Split", split_path));
  IGNIS_RETURN_IF_ERROR(equals(split, "behavior", "Isolated", split_path));
  IGNIS_RETURN_IF_ERROR(equals(split, "invert", false, split_path));
  const auto& pattern = field(split, "pattern");
  IGNIS_RETURN_IF_ERROR(fields(pattern, "pre_tokenizer.pretokenizers[0].pattern", {"Regex"}));
  const auto& regex = field(pattern, "Regex");
  if (regex == kQwenPattern) data.pretokenizer = PretokenizerKind::kQwen2;
  else if (regex == kLlamaPattern) data.pretokenizer = PretokenizerKind::kLlama3;
  else if (regex == kQwen4Pattern) data.pretokenizer = PretokenizerKind::kQwen4;
  else return unimplemented("pre_tokenizer.pretokenizers[0].pattern.Regex");

  constexpr auto bytes_path = "pre_tokenizer.pretokenizers[1]";
  IGNIS_RETURN_IF_ERROR(read_byte_level(sequence[1], bytes_path));
  IGNIS_RETURN_IF_ERROR(equals(sequence[1], "add_prefix_space", false, bytes_path));
  return equals(sequence[1], "use_regex", false, bytes_path);
}
Status read_model(const json& model, TokenizerData& data) {
  IGNIS_RETURN_IF_ERROR(fields(model, "model", {"type", "dropout", "unk_token",
      "continuing_subword_prefix", "end_of_word_suffix", "fuse_unk", "byte_fallback",
      "ignore_merges", "vocab", "merges"}));
  IGNIS_RETURN_IF_ERROR(equals(model, "type", "BPE", "model"));
  for (const auto* key : {"dropout", "unk_token"}) {
    IGNIS_RETURN_IF_ERROR(equals(model, key, nullptr, "model"));
  }
  for (const auto* key : {"fuse_unk", "byte_fallback"}) {
    if (model.contains(key)) IGNIS_RETURN_IF_ERROR(equals(model, key, false, "model"));
  }
  for (const auto* key : {"continuing_subword_prefix", "end_of_word_suffix"}) {
    const auto& value = field(model, key);
    if (!value.is_null() && value != "") return unimplemented(str_cat("model.", key));
  }
  if (model.contains("ignore_merges")) {
    if (!model["ignore_merges"].is_boolean()) return data_loss("model.ignore_merges");
    data.bpe.ignore_merges = model["ignore_merges"].get<bool>();
  }
  const auto& vocab = field(model, "vocab");
  if (!vocab.is_object()) return data_loss("model.vocab");
  for (const auto& [token, value] : vocab.items()) {
    IGNIS_ASSIGN_OR_RETURN(auto id, read_id(value, "model.vocab"));
    IGNIS_RETURN_IF_ERROR(add_entry(data, id, token, false));
    data.bpe.vocab.emplace(token, id);
  }
  IGNIS_RETURN_IF_ERROR(data.bpe.prepare_bytes());
  const auto& merges = field(model, "merges");
  if (!merges.is_array()) return data_loss("model.merges");
  size_t rank = 0;
  for (const auto& merge : merges) {
    std::string_view left, right;
    if (merge.is_string()) {
      const std::string_view pair = merge.get_ref<const std::string&>();
      const auto split = pair.find(' ');
      if (split == std::string_view::npos || split == 0 || split + 1 == pair.size() ||
          pair.find(' ', split + 1) != std::string_view::npos) {
        return data_loss("model.merges: malformed pair");
      }
      left = pair.substr(0, split);
      right = pair.substr(split + 1);
    } else if (merge.is_array() && merge.size() == 2 && merge[0].is_string() &&
               merge[1].is_string()) {
      left = merge[0].get_ref<const std::string&>();
      right = merge[1].get_ref<const std::string&>();
    } else {
      return data_loss("model.merges: malformed pair");
    }
    if (left.empty() || right.empty()) return data_loss("model.merges: empty token");
    const auto& tokens = data.bpe.vocab;
    const auto l = tokens.find(left);
    const auto r = tokens.find(right);
    const auto merged = tokens.find(std::string(left).append(right));
    if (l == tokens.end() || r == tokens.end() || merged == tokens.end()) {
      return data_loss("model.merges: token missing from vocab");
    }
    if (!data.bpe.merges.emplace(Bpe::pair_key(l->second, r->second),
                                 Bpe::Merge{rank++, merged->second}).second) {
      return data_loss("model.merges: duplicate pair");
    }
  }
  return {};
}
Status read_added(const json& value, TokenizerData& data) {
  if (!value.is_array()) return data_loss("added_tokens: expected array");
  for (const auto& entry : value) {
    IGNIS_RETURN_IF_ERROR(fields(entry, "added_tokens[]", {"id", "content", "single_word", "lstrip",
                                                         "rstrip", "normalized", "special"}));
    for (const auto* flag : {"single_word", "lstrip", "rstrip", "normalized"}) {
      IGNIS_RETURN_IF_ERROR(equals(entry, flag, false, "added_tokens[]"));
    }
    const auto& content = field(entry, "content");
    const auto& special = field(entry, "special");
    if (!content.is_string() || !special.is_boolean()) return data_loss("invalid added_tokens entry");
    const auto& token = content.get_ref<const std::string&>();
    IGNIS_ASSIGN_OR_RETURN(auto id, read_id(field(entry, "id"), "added_tokens[].id"));
    const auto existing = data.bpe.vocab.find(token);
    if (existing != data.bpe.vocab.end() && existing->second != id) {
      return data_loss("added token conflicts with model vocab");
    }
    IGNIS_RETURN_IF_ERROR(add_entry(data, id, token, special.get<bool>()));
    IGNIS_RETURN_IF_ERROR(data.added.insert(token, id));
    data.added_ids.emplace(token, id);
  }
  return {};
}

Status read_post_leaf(const json& value, TokenizerData& data, std::string_view path) {
  if (value.is_null()) return {};
  const auto& type = field(value, "type");
  if (type == "ByteLevel") return read_byte_level(value, path);
  if (type != "TemplateProcessing") return unimplemented(str_cat(path, ".type"));
  IGNIS_RETURN_IF_ERROR(fields(value, path, {"type", "single", "pair", "special_tokens"}));
  const auto& single = field(value, "single");
  const auto& special_tokens = field(value, "special_tokens");
  if (!single.is_array() || !special_tokens.is_object()) return data_loss(str_cat(path, ".single"));
  for (const auto& [name, item] : special_tokens.items()) {
    IGNIS_RETURN_IF_ERROR(fields(item, str_cat(path, ".special_tokens.", name), {"id", "ids", "tokens"}));
  }
  std::vector<int32_t> composed;
  int sequence_count = 0;
  for (const auto& entry : single) {
    IGNIS_RETURN_IF_ERROR(fields(entry, str_cat(path, ".single[]"), {"Sequence", "SpecialToken"}));
    if (entry.size() != 1) return data_loss(str_cat(path, ".single[]"));
    if (entry.contains("Sequence")) {
      const auto& seq = entry["Sequence"];
      IGNIS_RETURN_IF_ERROR(fields(seq, str_cat(path, ".single[].Sequence"), {"id", "type_id"}));
      IGNIS_RETURN_IF_ERROR(equals(seq, "id", "A", str_cat(path, ".single[].Sequence")));
      ++sequence_count;
      composed.insert(composed.end(), data.single_template.begin(), data.single_template.end());
    } else {
      const auto& special = entry["SpecialToken"];
      IGNIS_RETURN_IF_ERROR(fields(special, str_cat(path, ".single[].SpecialToken"), {"id", "type_id"}));
      const auto& name = field(special, "id");
      if (!name.is_string()) return data_loss(str_cat(path, ".single[].SpecialToken.id"));
      const auto it = special_tokens.find(name.get_ref<const std::string&>());
      if (it == special_tokens.end()) return data_loss(str_cat(path, ".special_tokens: missing ", name.dump()));
      const auto& ids = field(*it, "ids");
      if (!ids.is_array() || ids.empty()) return data_loss(str_cat(path, ".special_tokens.ids"));
      for (const auto& raw : ids) {
        IGNIS_ASSIGN_OR_RETURN(auto id, read_id(raw, str_cat(path, ".special_tokens.ids")));
        if (data.entries.find(id) == data.entries.end()) return data_loss("template references unknown id");
        composed.push_back(id);
      }
    }
  }
  if (sequence_count != 1) return unimplemented(str_cat(path, ".single: expected one Sequence A"));
  data.single_template = std::move(composed);
  return {};
}
Status read_post(const json& value, TokenizerData& data) {
  constexpr size_t max_depth = 64;
  constexpr size_t max_nodes = 4096;
  struct Node {
    const json* value;
    std::string path;
    size_t depth;
  };
  std::vector<Node> pending{{&value, "post_processor", 1}};
  size_t nodes = 1;
  while (!pending.empty()) {
    auto node = std::move(pending.back());
    pending.pop_back();
    if (field(*node.value, "type") != "Sequence") {
      IGNIS_RETURN_IF_ERROR(read_post_leaf(*node.value, data, node.path));
      continue;
    }
    IGNIS_RETURN_IF_ERROR(fields(*node.value, node.path, {"type", "processors"}));
    const auto& children = field(*node.value, "processors");
    if (!children.is_array()) return data_loss(str_cat(node.path, ".processors"));
    if ((!children.empty() && node.depth == max_depth) || children.size() > max_nodes - nodes) {
      return data_loss("post_processor: nesting or node limit exceeded");
    }
    nodes += children.size();
    for (size_t i = children.size(); i > 0; --i) {
      pending.push_back({&children[i - 1], str_cat(node.path, ".processors[", i - 1, "]"),
                         node.depth + 1});
    }
  }
  return {};
}
}  // namespace

Result<TokenizerData> parse_tokenizer_json(std::string_view source) {
  try {
    bool too_deep = false;
    const auto check_depth = [&](int depth, json::parse_event_t, json&) {
      if (depth > 256) too_deep = true;
      return !too_deep;
    };
    const auto document = json::parse(source, check_depth, false);
    if (too_deep) return data_loss("tokenizer JSON: nesting limit exceeded");
    IGNIS_RETURN_IF_ERROR(fields(document, "$", {"version", "truncation", "padding", "added_tokens",
        "normalizer", "pre_tokenizer", "post_processor", "decoder", "model"}));
    for (const auto* feature : {"truncation", "padding"}) {
      IGNIS_RETURN_IF_ERROR(equals(document, feature, nullptr, "$"));
    }
    if (document.contains("version")) IGNIS_RETURN_IF_ERROR(equals(document, "version", "1.0", "$"));
    TokenizerData data;
    const auto& normalizer = field(document, "normalizer");
    if (!normalizer.is_null()) {
      IGNIS_RETURN_IF_ERROR(fields(normalizer, "normalizer", {"type"}));
      IGNIS_RETURN_IF_ERROR(equals(normalizer, "type", "NFC", "normalizer"));
      data.nfc = true;
    }
    IGNIS_RETURN_IF_ERROR(read_pre(field(document, "pre_tokenizer"), data));
    IGNIS_RETURN_IF_ERROR(read_model(field(document, "model"), data));
    if (document.contains("added_tokens")) {
      IGNIS_RETURN_IF_ERROR(read_added(document["added_tokens"], data));
    }
    IGNIS_RETURN_IF_ERROR(read_byte_level(field(document, "decoder"), "decoder"));
    data.single_template.push_back(-1);
    IGNIS_RETURN_IF_ERROR(read_post(field(document, "post_processor"), data));
    return data;
  } catch (const json::exception& e) {
    return data_loss(str_cat("tokenizer JSON: ", e.what()));
  }
}

}  // namespace ignis::detail
