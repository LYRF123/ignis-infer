#include "ignis/core/tensor_view.h"

#include <algorithm>

namespace ignis {

Result<TensorView> TensorView::make(void* data, DType dtype, Shape shape, Device device) {
  std::array<int64_t, kMaxRank> strides{};
  int64_t stride = 1;
  for (int i = shape.rank() - 1; i >= 0; --i) {
    strides[i] = stride;
    if (i > 0 && __builtin_mul_overflow(stride, shape[i], &stride)) {
      if (shape.numel()) return invalid_argument("tensor stride overflow");
      // An empty view does not address elements through this unrepresentable stride.
      stride = 0;
    }
  }
  return make_strided(data, dtype, shape, {strides.data(), shape.dims().size()}, device);
}

Result<TensorView> TensorView::make_strided(void* data, DType dtype, Shape shape,
                                          std::span<const int64_t> strides, Device device) {
  const size_t item = dtype_size(dtype);
  if (!item || (!data && shape.numel()) || reinterpret_cast<uintptr_t>(data) % item ||
      strides.size() != shape.dims().size()) {
    return invalid_argument("invalid tensor data, dtype, alignment, or strides");
  }
  const auto elements = shape.numel();
  if (static_cast<uint64_t>(elements) > SIZE_MAX / item) {
    return invalid_argument("tensor byte size overflow");
  }
  size_t last = 0;
  for (int i = 0; i < shape.rank(); ++i) {
    if (strides[i] < 0) return invalid_argument("negative stride");
    if (elements) {
      size_t delta;
      if (__builtin_mul_overflow(static_cast<size_t>(shape[i] - 1),
                                 static_cast<size_t>(strides[i]), &delta) ||
          __builtin_add_overflow(last, delta, &last)) {
        return invalid_argument("strided tensor span overflow");
      }
    }
  }
  if (elements && (last >= SIZE_MAX / item ||
      (last + 1) * item > UINTPTR_MAX - reinterpret_cast<uintptr_t>(data))) {
    return invalid_argument("tensor byte span overflow");
  }
  TensorView result;
  result.data_ = data;
  result.dtype_ = dtype;
  result.shape_ = shape;
  result.device_ = device;
  result.defined_ = true;
  std::copy(strides.begin(), strides.end(), result.strides_.begin());
  return result;
}

DType TensorView::dtype() const noexcept { return dtype_; }
const Shape& TensorView::shape() const noexcept { return shape_; }
Device TensorView::device() const noexcept { return device_; }
int TensorView::rank() const noexcept { return shape_.rank(); }
int64_t TensorView::dim(int i) const { return shape_[i]; }
int64_t TensorView::stride(int i) const {
  IGNIS_CHECK(i >= -rank() && i < rank());
  return strides_[i < 0 ? rank() + i : i];
}
std::span<const int64_t> TensorView::strides() const noexcept {
  return {strides_.data(), shape_.dims().size()};
}
int64_t TensorView::numel() const noexcept { return defined_ ? shape_.numel() : 0; }
size_t TensorView::nbytes() const noexcept { return static_cast<size_t>(numel()) * dtype_size(dtype_); }
bool TensorView::is_contiguous() const noexcept {
  if (!defined_) return false;
  if (!numel()) return true;
  int64_t expected = 1;
  for (int i = rank() - 1; i >= 0; --i) {
    if (dim(i) > 1 && strides_[i] != expected) return false;
    expected *= dim(i);
  }
  return true;
}
Result<TensorView> TensorView::reshape(Shape s) const {
  if (!is_contiguous() || s.numel() != numel()) return invalid_argument("invalid reshape");
  return make(data_, dtype_, s, device_);
}
Result<TensorView> TensorView::slice(int axis, int64_t begin, int64_t end) const {
  if (axis < 0) axis += rank();
  if (!defined_ || axis < 0 || axis >= rank() || begin < 0 || end < begin || end > dim(axis)) {
    return invalid_argument("invalid slice");
  }
  std::array<int64_t, kMaxRank> dimensions{};
  std::copy(shape_.dims().begin(), shape_.dims().end(), dimensions.begin());
  dimensions[axis] = end - begin;
  IGNIS_ASSIGN_OR_RETURN(auto s, Shape::from_dims({dimensions.data(), shape_.dims().size()}));
  auto* p = static_cast<std::byte*>(data_);
  if (s.numel() && p) p += static_cast<size_t>(begin) * strides_[axis] * dtype_size(dtype_);
  return make_strided(p, dtype_, s, strides(), device_);
}
Result<TensorView> TensorView::select(int axis, int64_t index) const {
  if (axis < 0) axis += rank();
  if (!defined_ || axis < 0 || axis >= rank() || index < 0 || index >= dim(axis)) {
    return invalid_argument("invalid selection");
  }
  std::array<int64_t, kMaxRank> dimensions{}, steps{};
  size_t count = 0;
  for (int i = 0; i < rank(); ++i) {
    if (i == axis) continue;
    dimensions[count] = dim(i);
    steps[count++] = stride(i);
  }
  IGNIS_ASSIGN_OR_RETURN(auto s, Shape::from_dims({dimensions.data(), count}));
  auto* p = static_cast<std::byte*>(data_);
  if (s.numel() && p) p += static_cast<size_t>(index) * strides_[axis] * dtype_size(dtype_);
  return make_strided(p, dtype_, s, {steps.data(), count}, device_);
}
std::string TensorView::to_string() const {
  return defined_ ? str_cat(dtype_name(dtype_), shape_.to_string(), " ", device_.to_string())
                  : "undefined";
}

}  // namespace ignis
