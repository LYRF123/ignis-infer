#pragma once

#include <cstdint>

namespace ignis::detail {

inline int64_t ceil_div(int64_t value, int64_t divisor) noexcept {
  return value / divisor + (value % divisor != 0);
}

}  // namespace ignis::detail
