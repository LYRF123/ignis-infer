#pragma once

#include <cstddef>
#include <filesystem>

#include "ignis/core/result.h"

namespace ignis::detail {

class MappedFile {
 public:
  MappedFile() = default;
  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;
  ~MappedFile();
  static Result<MappedFile> open(const std::filesystem::path& path);
  static Result<MappedFile> open_shard(int model_fd, const std::filesystem::path& path);
  const std::byte* data() const noexcept { return data_; }
  size_t size() const noexcept { return size_; }

 private:
  static Result<MappedFile> map_fd(int fd, const std::filesystem::path& path);
  void reset() noexcept;
  const std::byte* data_ = nullptr;
  size_t size_ = 0;
};

}  // namespace ignis::detail
