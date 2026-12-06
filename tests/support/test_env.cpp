#include "support/test_env.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace ignis::test {

std::filesystem::path golden_dir() {
  const char* dir = std::getenv("IGNIS_GOLDEN_DIR");
  return dir && *dir ? dir : "/workdir/ignis-golden";
}
bool golden_required() {
  const char* value = std::getenv("IGNIS_REQUIRE_GOLDEN");
  return value && std::string_view(value) == "1";
}
Result<SafetensorsFile> load_golden(const std::filesystem::path& path) {
  return SafetensorsFile::open(golden_dir() / path);
}
ScopedTempDir::ScopedTempDir() {
  std::string pattern = (std::filesystem::path(testing::TempDir()) / "ignis-XXXXXX").string();
  const char* path = ::mkdtemp(pattern.data());
  IGNIS_CHECK(path);
  path_ = path;
}
ScopedTempDir::~ScopedTempDir() {
  std::error_code ignored;
  std::filesystem::remove_all(path_, ignored);
}
float max_abs_diff(std::span<const float> a, std::span<const float> b) {
  IGNIS_CHECK(a.size() == b.size());
  float result = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] == b[i]) continue;
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<float>::infinity();
    result = std::max(result, std::abs(a[i] - b[i]));
  }
  return result;
}
size_t argmax(std::span<const float> values) {
  IGNIS_CHECK(!values.empty());
  return static_cast<size_t>(std::max_element(values.begin(), values.end()) - values.begin());
}

}  // namespace ignis::test
