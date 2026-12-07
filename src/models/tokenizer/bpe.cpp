#include "models/tokenizer/bpe.h"

#include <queue>
#include <tuple>

#include "models/tokenizer/byte_level.h"
#include "models/tokenizer/unicode.h"

namespace ignis::detail {

Status Bpe::prepare_bytes() {
  for (size_t i = 0; i < byte_ids.size(); ++i) {
    std::string token;
    append_utf8(token, kByteCodepoints[i]);
    const auto it = vocab.find(token);
    if (it == vocab.end()) return unimplemented(str_cat("model.vocab lacks byte ", i));
    byte_ids[i] = it->second;
  }
  return {};
}

uint64_t Bpe::pair_key(int32_t left, int32_t right) noexcept {
  return (static_cast<uint64_t>(left) << 32) | static_cast<uint32_t>(right);
}

void Bpe::encode(std::string_view raw, std::vector<int32_t>& output) const {
  if (raw.empty()) return;
  if (ignore_merges) {
    const auto it = vocab.find(byte_encode(raw));
    if (it != vocab.end()) {
      output.push_back(it->second);
      return;
    }
  }
  const size_t none = raw.size();
  struct Node { size_t prev, next; int32_t id; };
  struct Candidate { size_t rank, pos; uint64_t key; int32_t merged; };
  const auto later = [](const Candidate& a, const Candidate& b) {
    return std::tie(a.rank, a.pos) > std::tie(b.rank, b.pos);
  };
  std::vector<Node> nodes;
  nodes.reserve(none);
  for (size_t i = 0; i < none; ++i) {
    nodes.push_back({i == 0 ? none : i - 1, i + 1, byte_ids[static_cast<uint8_t>(raw[i])]});
  }
  std::priority_queue<Candidate, std::vector<Candidate>, decltype(later)> queue(later);
  const auto enqueue = [&](size_t i) {
    if (i == none || nodes[i].next == none) return;
    const auto key = pair_key(nodes[i].id, nodes[nodes[i].next].id);
    const auto it = merges.find(key);
    if (it != merges.end()) queue.push({it->second.rank, i, key, it->second.id});
  };
  for (size_t i = 0; i < none; ++i) enqueue(i);
  while (!queue.empty()) {
    const auto item = queue.top();
    queue.pop();
    auto& left = nodes[item.pos];
    const auto neighbor = left.next;
    if (left.id < 0 || neighbor == none) continue;
    auto& right = nodes[neighbor];
    if (item.key != pair_key(left.id, right.id)) continue;
    left.id = item.merged;
    left.next = right.next;
    if (left.next != none) nodes[left.next].prev = item.pos;
    right.id = -1;
    enqueue(left.prev);
    enqueue(item.pos);
  }
  for (size_t i = 0; i != none; i = nodes[i].next) output.push_back(nodes[i].id);
}

}  // namespace ignis::detail
