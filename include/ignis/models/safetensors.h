#pragma once

#include <cstddef>
#include <filesystem>
#include <map>
#include <memory>
#include <vector>
#include "ignis/core/tensor_view.h"

namespace ignis {
namespace detail { class MappedFile; }

struct TensorInfo { std::string name; DType dtype; Shape shape; uint64_t begin = 0, end = 0; };

class SafetensorsFile {                    // move-only; owns MappedFile (PROT_READ, MAP_PRIVATE)
 public:
  SafetensorsFile(SafetensorsFile&&) noexcept;
  SafetensorsFile& operator=(SafetensorsFile&&) noexcept;
  ~SafetensorsFile();
  static Result<SafetensorsFile> open(const std::filesystem::path& path);
  const std::vector<TensorInfo>& tensors() const noexcept;            // sorted by name
  const TensorInfo* find(std::string_view name) const noexcept;
  const std::map<std::string, std::string>& metadata() const noexcept;
  Result<TensorView> view(std::string_view name) const;               // zero-copy; misaligned → kFailedPrecondition
  const std::byte* data_base() const noexcept;  size_t data_size() const noexcept;
  const std::filesystem::path& path() const noexcept;
 private:
  friend class WeightStore;
  static Result<SafetensorsFile> open_shard(int model_fd, const std::filesystem::path& path);
  static Result<SafetensorsFile> parse(const std::filesystem::path& path, detail::MappedFile mapped);
  struct Impl;
  explicit SafetensorsFile(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

class SafetensorsWriter {
 public:
  Status add(std::string name, DType dtype, Shape shape, std::span<const std::byte> bytes);  // copies; size check; dup → kInvalidArgument
  void set_metadata(std::string key, std::string value);
  Status write(const std::filesystem::path& path) const;
  // header: JSON with keys sorted, padded with ' ' so (8 + N) % 8 == 0; data order: (dtype_size desc, name asc);
  // writes path+".tmp" then rename().
 private:
  struct Entry {
    DType dtype;
    Shape shape;
    std::vector<std::byte> bytes;
  };
  std::map<std::string, Entry> entries_;
  std::map<std::string, std::string> metadata_;
};

}  // namespace ignis
