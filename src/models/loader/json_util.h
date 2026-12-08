#pragma once

#include <cerrno>
#include <filesystem>
#include <fstream>
#include <iterator>

#include <nlohmann/json.hpp>

#include "ignis/core/result.h"

namespace ignis::detail {

inline Result<std::string> read_text(const std::filesystem::path& path) {
  std::error_code ec;
  if (std::filesystem::is_directory(path, ec)) {
    return io_error(str_cat("cannot read directory ", path.string()));
  }
  errno = 0;
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    if (errno == ENOENT || errno == ENOTDIR) return not_found(path.string());
    return io_error(str_cat("cannot open ", path.string()));
  }
  std::string text;
  char chunk[8192];
  while (input.read(chunk, sizeof(chunk))) text.append(chunk, sizeof(chunk));
  text.append(chunk, static_cast<size_t>(input.gcount()));
  if (!input.eof() || input.bad()) return io_error(str_cat("cannot read ", path.string()));
  return text;
}

inline bool json_i64(const nlohmann::json& value, int64_t& output) {
  if (!value.is_number_integer()) return false;
  if (value.is_number_unsigned() && value.get<uint64_t>() > INT64_MAX) return false;
  output = value.get<int64_t>();
  return true;
}

}  // namespace ignis::detail
