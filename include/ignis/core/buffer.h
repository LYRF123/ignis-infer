#pragma once

#include "ignis/core/allocator.h"
#include "ignis/core/tensor_view.h"

namespace ignis {

class Buffer {                       // RAII, move-only
 public:
  Buffer() noexcept = default;
  static Result<Buffer> allocate(Allocator& alloc, size_t bytes, size_t alignment = kDefaultAlignment);
  Buffer(Buffer&&) noexcept;  Buffer& operator=(Buffer&&) noexcept;
  Buffer(const Buffer&) = delete;  Buffer& operator=(const Buffer&) = delete;
  ~Buffer();
  void* data() const noexcept;  size_t size() const noexcept;  Device device() const noexcept;
  Result<TensorView> view(DType dtype, Shape shape, size_t byte_offset = 0) const;  // bounds-checked
  void reset() noexcept;
 private:
  Allocator* alloc_ = nullptr; void* data_ = nullptr; size_t size_ = 0, alignment_ = 0;
};

}  // namespace ignis
