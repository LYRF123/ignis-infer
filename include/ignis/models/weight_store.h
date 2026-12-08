#pragma once

#include "ignis/core/buffer.h"
#include "ignis/models/safetensors.h"

namespace ignis {

struct WeightFilter { std::vector<std::string> skip_prefixes; };

class WeightStore {                       // immutable after open; share via shared_ptr
 public:
  // dir/model.safetensors.index.json if present (weight_map), else dir/model.safetensors.
  static Result<std::shared_ptr<const WeightStore>> open_dir(const std::filesystem::path& dir);
  static Result<std::shared_ptr<const WeightStore>> open_dir(
      const std::filesystem::path& dir, const WeightFilter& filter);
  static Result<std::shared_ptr<const WeightStore>> open_files(std::span<const std::filesystem::path> files);
  bool contains(std::string_view name) const noexcept;
  Result<TensorView> get(std::string_view name) const;     // kNotFound with name
  std::vector<std::string> names() const;
  size_t num_aligned_copies() const noexcept;
  size_t num_skipped() const noexcept { return skipped_.size(); }
  std::span<const std::string> skipped_names() const noexcept { return skipped_; }
 private:
  static Result<std::shared_ptr<const WeightStore>> open_impl(
      std::span<const std::filesystem::path> paths,
      const std::map<std::string, std::filesystem::path>* index, const WeightFilter& filter,
      int model_fd = -1);
  std::vector<SafetensorsFile> files_;
  std::map<std::string, TensorView, std::less<>> views_;
  std::vector<Buffer> aligned_;
  std::vector<std::string> skipped_;
};

}  // namespace ignis
