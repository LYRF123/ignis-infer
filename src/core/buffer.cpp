#include "ignis/core/buffer.h"

namespace ignis {

Result<Buffer> Buffer::allocate(Allocator& alloc, size_t bytes, size_t alignment) {
  IGNIS_ASSIGN_OR_RETURN(auto p, alloc.allocate(bytes, alignment));
  Buffer result;
  result.alloc_ = &alloc;
  result.data_ = p;
  result.size_ = bytes;
  result.alignment_ = alignment;
  return result;
}

Buffer::Buffer(Buffer&& other) noexcept { *this = std::move(other); }
Buffer& Buffer::operator=(Buffer&& other) noexcept {
  if (this != &other) {
    reset();
    alloc_ = std::exchange(other.alloc_, nullptr);
    data_ = std::exchange(other.data_, nullptr);
    size_ = std::exchange(other.size_, 0);
    alignment_ = std::exchange(other.alignment_, 0);
  }
  return *this;
}
Buffer::~Buffer() { reset(); }
void* Buffer::data() const noexcept { return data_; }
size_t Buffer::size() const noexcept { return size_; }
Device Buffer::device() const noexcept { return alloc_ ? alloc_->device() : Device::cpu(); }

Result<TensorView> Buffer::view(DType dtype, Shape shape, size_t byte_offset) const {
  const size_t item = dtype_size(dtype);
  if (!item) return invalid_argument("invalid buffer view dtype");
  if (byte_offset > size_ || static_cast<uint64_t>(shape.numel()) > (size_ - byte_offset) / item) {
    return out_of_range("buffer view exceeds allocation");
  }
  return TensorView::make(data_ ? static_cast<std::byte*>(data_) + byte_offset : nullptr,
                          dtype, shape, device());
}

void Buffer::reset() noexcept {
  if (alloc_) alloc_->deallocate(data_, size_, alignment_);
  alloc_ = nullptr;
  data_ = nullptr;
  size_ = 0;
  alignment_ = 0;
}

}  // namespace ignis
