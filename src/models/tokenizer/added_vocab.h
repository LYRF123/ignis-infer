#pragma once

#include <map>
#include <optional>
#include <string_view>
#include <vector>

#include "ignis/core/result.h"

namespace ignis::detail {

class AddedVocab {
 public:
  Status insert(std::string_view text, int32_t id);
  struct Match { size_t length; int32_t id; };
  std::optional<Match> match(std::string_view suffix) const;

 private:
  struct Node {
    std::map<unsigned char, size_t> children;
    int32_t id = -1;
  };
  std::vector<Node> nodes_{1};
};

}  // namespace ignis::detail
