#pragma once

#include <type_traits>
#include <utility>
#include <variant>
#include "ignis/core/macros.h"
#include "ignis/core/status.h"

namespace ignis {

template <class T>
class [[nodiscard]] Result {
  static_assert(!std::is_reference_v<T> && !std::is_same_v<std::remove_cv_t<T>, Status>);
 public:
  Result(T value) : value_(std::in_place_index<1>, std::move(value)) {}
  Result(Status status) : value_(std::move(status)) { IGNIS_CHECK(!std::get<0>(value_).ok()); }
  bool ok() const noexcept { return value_.index() == 1; }
  Status status() const& { return ok() ? Status() : std::get<0>(value_); }
  Status status() && { return ok() ? Status() : std::move(std::get<0>(value_)); }
  T& value() & { IGNIS_CHECK(ok()); return std::get<1>(value_); }
  const T& value() const& { IGNIS_CHECK(ok()); return std::get<1>(value_); }
  T&& value() && { IGNIS_CHECK(ok()); return std::move(std::get<1>(value_)); }
  T* operator->() { return &value(); }
  const T* operator->() const { return &value(); }
  T& operator*() & { return value(); }
  const T& operator*() const& { return value(); }
 private:
  std::variant<Status, T> value_;
};

}  // namespace ignis
