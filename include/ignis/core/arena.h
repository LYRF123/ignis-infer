#pragma once

#include "ignis/core/buffer.h"

namespace ignis {

class Arena {                        // bump allocator over one Buffer; never grows; move-only
 public:
  struct Marker { size_t offset = 0; };
  Arena() noexcept = default;
  Arena(Arena&& other) noexcept;
  Arena& operator=(Arena&& other) noexcept;
  ~Arena();
  static Result<Arena> create(Allocator& alloc, size_t capacity_bytes);
  Result<void*> allocate(size_t bytes, size_t alignment = kDefaultAlignment);   // kResourceExhausted w/ requested/used/capacity
  Result<TensorView> allocate_tensor(DType dtype, Shape shape);                 // contiguous, 64-aligned
  Marker mark() const noexcept;
  void reset_to(Marker m) noexcept;   // IGNIS_CHECK(m.offset <= used)
  void reset() noexcept;
  size_t used() const noexcept;  size_t capacity() const noexcept;  size_t high_water() const noexcept;
 private:
  Buffer storage_; size_t offset_ = 0, high_water_ = 0;
};
class ArenaScope {                   // restores mark on destruction (success or error path)
 public:
  explicit ArenaScope(Arena& a) noexcept;  ~ArenaScope();
  ArenaScope(const ArenaScope&) = delete;  ArenaScope& operator=(const ArenaScope&) = delete;
 private:
  Arena& arena_; Arena::Marker mark_;
};

}  // namespace ignis
