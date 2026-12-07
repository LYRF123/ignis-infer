#pragma once

#include <cstddef>

#if defined(__SANITIZE_ADDRESS__)
#include <sanitizer/asan_interface.h>
#endif

namespace ignis::detail {

inline void poison(void* data, size_t bytes) noexcept {
#if defined(__SANITIZE_ADDRESS__)
  if (bytes) __asan_poison_memory_region(data, bytes);
#else
  (void)data;
  (void)bytes;
#endif
}
inline void unpoison(void* data, size_t bytes) noexcept {
#if defined(__SANITIZE_ADDRESS__)
  if (bytes) __asan_unpoison_memory_region(data, bytes);
#else
  (void)data;
  (void)bytes;
#endif
}

}  // namespace ignis::detail
