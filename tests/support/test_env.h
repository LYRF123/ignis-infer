#pragma once

#include <span>

#include <gtest/gtest.h>

#include "ignis/models/safetensors.h"

namespace ignis::test {

std::filesystem::path golden_dir();
bool golden_required();
Result<SafetensorsFile> load_golden(const std::filesystem::path& path);
float max_abs_diff(std::span<const float> a, std::span<const float> b);
size_t argmax(std::span<const float> values);

class ScopedTempDir {
 public:
  ScopedTempDir();
  ~ScopedTempDir();
  ScopedTempDir(const ScopedTempDir&) = delete;
  ScopedTempDir& operator=(const ScopedTempDir&) = delete;
  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

template <class T>
TensorView view(T* data, Shape shape) {
  using Item = std::remove_const_t<T>;
  return TensorView::make(const_cast<Item*>(data), dtype_of_v<Item>, shape).value();
}

}  // namespace ignis::test

#define IGNIS_GOLDEN_OR_SKIP(relpath)                                                         \
  do {                                                                                       \
    const auto ignis_golden_path = ::ignis::test::golden_dir() / (relpath);                    \
    if (!std::filesystem::is_regular_file(ignis_golden_path)) {                                \
      if (::ignis::test::golden_required()) FAIL() << "Missing golden: " << ignis_golden_path; \
      GTEST_SKIP() << "Missing golden: " << ignis_golden_path;                                \
    }                                                                                        \
  } while (false)
