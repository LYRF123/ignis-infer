#include "models/tokenizer/added_vocab.h"

namespace ignis::detail {

Status AddedVocab::insert(std::string_view text, int32_t id) {
  if (text.empty()) return data_loss("empty added token");
  size_t node = 0;
  for (unsigned char byte : text) {
    const auto [it, inserted] = nodes_[node].children.emplace(byte, nodes_.size());
    node = it->second;
    if (inserted) nodes_.emplace_back();
  }
  if (nodes_[node].id >= 0) return data_loss("duplicate added token");
  nodes_[node].id = id;
  return {};
}
std::optional<AddedVocab::Match> AddedVocab::match(std::string_view suffix) const {
  std::optional<Match> last;
  size_t node = 0;
  for (size_t i = 0; i < suffix.size(); ++i) {
    const auto& children = nodes_[node].children;
    const auto it = children.find(static_cast<unsigned char>(suffix[i]));
    if (it == children.end()) break;
    node = it->second;
    if (nodes_[node].id >= 0) last = Match{i + 1, nodes_[node].id};
  }
  return last;
}

}  // namespace ignis::detail
