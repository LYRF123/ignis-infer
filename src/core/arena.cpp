#include "ignis/core/arena.h"

#include <algorithm>
#include <bit>

#include "core/asan.h"

namespace ignis {

Arena::Arena(Arena&& other) noexcept { *this = std::move(other); }
Arena& Arena::operator=(Arena&& other) noexcept {
  if (this != &other) {
    if (storage_.device() == Device::cpu()) detail::unpoison(storage_.data(), capacity());
    storage_ = std::move(other.storage_);
    offset_ = std::exchange(other.offset_, 0);
    high_water_ = std::exchange(other.high_water_, 0);
  }
  return *this;
}
Arena::~Arena() {
  if (storage_.device() == Device::cpu()) detail::unpoison(storage_.data(), capacity());
}
Result<Arena> Arena::create(Allocator& alloc, size_t capacity_bytes) {
  Arena arena;
  IGNIS_ASSIGN_OR_RETURN(arena.storage_, Buffer::allocate(alloc, capacity_bytes));
  if (alloc.device() == Device::cpu()) detail::poison(arena.storage_.data(), capacity_bytes);
  return arena;
}

Result<void*> Arena::allocate(size_t bytes, size_t alignment) {
  if (!std::has_single_bit(alignment)) return invalid_argument("invalid arena alignment");
  if (!bytes) return static_cast<void*>(nullptr);
  const uintptr_t current = reinterpret_cast<uintptr_t>(storage_.data()) + offset_;
  const size_t padding = (uintptr_t{0} - current) & (alignment - 1);
  if (padding > capacity() - offset_ || bytes > capacity() - offset_ - padding) {
    return resource_exhausted(str_cat("arena requested=", bytes, " used=", offset_,
                                       " capacity=", capacity()));
  }
  auto* p = static_cast<std::byte*>(storage_.data()) + offset_ + padding;
  offset_ += padding + bytes;
  high_water_ = std::max(high_water_, offset_);
  if (storage_.device() == Device::cpu()) detail::unpoison(p, bytes);
  return p;
}

Result<TensorView> Arena::allocate_tensor(DType dtype, Shape shape) {
  const size_t item = dtype_size(dtype);
  if (!item || static_cast<uint64_t>(shape.numel()) > SIZE_MAX / item) {
    return invalid_argument("invalid arena tensor size");
  }
  IGNIS_ASSIGN_OR_RETURN(auto p, allocate(static_cast<size_t>(shape.numel()) * item));
  return TensorView::make(p, dtype, shape, storage_.device());
}
Arena::Marker Arena::mark() const noexcept { return {offset_}; }
void Arena::reset_to(Marker m) noexcept {
  IGNIS_CHECK(m.offset <= offset_);
  offset_ = m.offset;
  if (offset_ < capacity() && storage_.device() == Device::cpu()) {
    detail::poison(static_cast<std::byte*>(storage_.data()) + offset_, capacity() - offset_);
  }
}
void Arena::reset() noexcept { reset_to({}); }
size_t Arena::used() const noexcept { return offset_; }
size_t Arena::capacity() const noexcept { return storage_.size(); }
size_t Arena::high_water() const noexcept { return high_water_; }
ArenaScope::ArenaScope(Arena& a) noexcept : arena_(a), mark_(a.mark()) {}
ArenaScope::~ArenaScope() { arena_.reset_to(mark_); }

}  // namespace ignis
