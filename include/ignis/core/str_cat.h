#pragma once

#include <locale>
#include <sstream>
#include <string>

namespace ignis {

template <class... Args>
std::string str_cat(const Args&... args) {
  std::ostringstream stream;
  stream.imbue(std::locale::classic());
  (stream << ... << args);
  return stream.str();
}

}  // namespace ignis
