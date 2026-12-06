#pragma once

#include <array>
#include <cstdint>
#include <initializer_list>
#include <span>
#include "ignis/core/result.h"

namespace ignis {

inline constexpr int kMaxRank = 6;
class Shape {
 public:
  constexpr Shape() noexcept = default;                 // rank 0, numel 1
  Shape(std::initializer_list<int64_t> dims);           // IGNIS_CHECK: rank<=6, dims>=0, no numel overflow
  static Result<Shape> from_dims(std::span<const int64_t> dims);   // same checks → kInvalidArgument
  int rank() const noexcept;
  int64_t dim(int i) const;                             // i in [-rank, rank); negative from end; IGNIS_CHECK
  int64_t operator[](int i) const { return dim(i); }
  std::span<const int64_t> dims() const noexcept;
  int64_t numel() const noexcept;
  std::string to_string() const;                        // "[2, 3]"
  friend bool operator==(const Shape& a, const Shape& b) noexcept;   // unused slots always 0
 private:
  std::array<int64_t, kMaxRank> dims_{};
  int32_t rank_ = 0;
};

}  // namespace ignis
