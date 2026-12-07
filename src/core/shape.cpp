#include "ignis/core/shape.h"

#include <algorithm>

namespace ignis {

Shape::Shape(std::initializer_list<int64_t> dims) {
  auto result = from_dims(dims);
  IGNIS_CHECK(result.ok());
  *this = *result;
}

Result<Shape> Shape::from_dims(std::span<const int64_t> dims) {
  if (dims.size() > kMaxRank) return invalid_argument("tensor rank exceeds six");
  bool empty = false;
  for (const auto dim : dims) {
    if (dim < 0) return invalid_argument("negative tensor dimension");
    empty |= dim == 0;
  }
  if (!empty) {
    int64_t size = 1;
    for (const auto dim : dims) {
      if (__builtin_mul_overflow(size, dim, &size)) return invalid_argument("tensor size overflow");
    }
  }
  Shape shape;
  shape.rank_ = static_cast<int32_t>(dims.size());
  std::copy(dims.begin(), dims.end(), shape.dims_.begin());
  return shape;
}

int Shape::rank() const noexcept { return rank_; }
int64_t Shape::dim(int i) const {
  IGNIS_CHECK(i >= -rank_ && i < rank_);
  return dims_[i < 0 ? rank_ + i : i];
}
std::span<const int64_t> Shape::dims() const noexcept { return {dims_.data(), static_cast<size_t>(rank_)}; }
int64_t Shape::numel() const noexcept {
  if (std::find(dims().begin(), dims().end(), 0) != dims().end()) return 0;
  int64_t count = 1;
  for (auto dim : dims()) count *= dim;
  return count;
}
std::string Shape::to_string() const {
  std::string value = "[";
  for (int i = 0; i < rank_; ++i) {
    if (i) value += ", ";
    value += std::to_string(dims_[i]);
  }
  return value + "]";
}
bool operator==(const Shape& a, const Shape& b) noexcept {
  return a.rank_ == b.rank_ && a.dims_ == b.dims_;
}

}  // namespace ignis
