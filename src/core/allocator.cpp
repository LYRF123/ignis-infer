#include "ignis/core/allocator.h"

#include <bit>
#include <new>

namespace ignis {

CpuAllocator& CpuAllocator::global() noexcept {
  static CpuAllocator allocator;
  return allocator;
}

Result<void*> CpuAllocator::allocate(size_t bytes, size_t alignment) {
  if (!std::has_single_bit(alignment) || alignment < alignof(std::max_align_t)) {
    return invalid_argument("invalid allocation alignment");
  }
  if (!bytes) return static_cast<void*>(nullptr);
  auto* p = ::operator new(bytes, std::align_val_t(alignment), std::nothrow);
  if (!p) return resource_exhausted(str_cat("cannot allocate ", bytes, " bytes"));
  const size_t used = bytes_in_use_.fetch_add(bytes, std::memory_order_relaxed) + bytes;
  size_t peak = peak_bytes_.load(std::memory_order_relaxed);
  while (used > peak && !peak_bytes_.compare_exchange_weak(peak, used, std::memory_order_relaxed)) {}
  return p;
}

void CpuAllocator::deallocate(void* p, size_t bytes, size_t alignment) noexcept {
  if (!p) return;
  ::operator delete(p, std::align_val_t(alignment));
  bytes_in_use_.fetch_sub(bytes, std::memory_order_relaxed);
}

size_t CpuAllocator::bytes_in_use() const noexcept { return bytes_in_use_.load(std::memory_order_relaxed); }
size_t CpuAllocator::peak_bytes() const noexcept { return peak_bytes_.load(std::memory_order_relaxed); }

}  // namespace ignis
