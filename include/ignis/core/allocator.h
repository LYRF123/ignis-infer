#pragma once

#include <atomic>
#include <cstddef>
#include "ignis/core/device.h"
#include "ignis/core/result.h"

namespace ignis {

inline constexpr size_t kDefaultAlignment = 64;
class Allocator {
 public:
  virtual ~Allocator() = default;
  // bytes==0 → returns nullptr with OK. alignment must be power of 2 and >= alignof(max_align_t).
  virtual Result<void*> allocate(size_t bytes, size_t alignment) = 0;
  virtual void deallocate(void* p, size_t bytes, size_t alignment) noexcept = 0;  // p==nullptr → no-op
  virtual Device device() const noexcept = 0;
  virtual std::string_view name() const noexcept = 0;
};
class CpuAllocator final : public Allocator {   // ::operator new(bytes, align_val_t, nothrow) → null ⇒ kResourceExhausted
 public:
  static CpuAllocator& global() noexcept;
  Result<void*> allocate(size_t bytes, size_t alignment) override;
  void deallocate(void* p, size_t bytes, size_t alignment) noexcept override;
  Device device() const noexcept override { return Device::cpu(); }
  std::string_view name() const noexcept override { return "cpu"; }
  size_t bytes_in_use() const noexcept;
  size_t peak_bytes() const noexcept;

 private:
  std::atomic<size_t> bytes_in_use_{0};
  std::atomic<size_t> peak_bytes_{0};
};

}  // namespace ignis
