#pragma once

#include "ignis/core/device.h"
#include "ignis/core/dtype.h"
#include "ignis/core/shape.h"

namespace ignis {

// Non-owning, possibly strided view. Strides in ELEMENTS. Never owns memory.
class TensorView {
 public:
  TensorView() noexcept = default;                      // !defined(); used for optional op args
  static Result<TensorView> make(void* data, DType dtype, Shape shape, Device device = Device::cpu());
  static Result<TensorView> make_strided(void* data, DType dtype, Shape shape,
                                         std::span<const int64_t> strides, Device device = Device::cpu());
  // make*: data must be non-null unless numel()==0; data % dtype_size == 0 else kInvalidArgument.
  bool defined() const noexcept { return defined_; }
  void* data() const noexcept { return data_; }
  template <class T> T* data_as() const {
    IGNIS_CHECK(defined_ && dtype_of_v<T> == dtype_);
    return static_cast<T*>(data_);
  }
  DType dtype() const noexcept;  const Shape& shape() const noexcept;  Device device() const noexcept;
  int rank() const noexcept;  int64_t dim(int i) const;  int64_t stride(int i) const;
  std::span<const int64_t> strides() const noexcept;
  int64_t numel() const noexcept;
  size_t nbytes() const noexcept;                       // numel * dtype_size (contiguous meaning)
  bool is_contiguous() const noexcept;                  // row-major dense
  Result<TensorView> reshape(Shape s) const;            // requires contiguous && same numel
  Result<TensorView> slice(int dim, int64_t begin, int64_t end) const;   // [begin, end)
  Result<TensorView> select(int dim, int64_t index) const;               // drops dim
  std::string to_string() const;
 private:
  void* data_ = nullptr; DType dtype_ = DType::kF32; Shape shape_;
  std::array<int64_t, kMaxRank> strides_{}; Device device_{}; bool defined_ = false;
};

}  // namespace ignis
