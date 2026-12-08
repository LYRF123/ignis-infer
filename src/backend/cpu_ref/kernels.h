#pragma once

#include "ignis/core/dtype.h"

namespace ignis::detail {

template <class W>
float weight_value(W item) noexcept {
  if constexpr (std::is_same_v<W, float>) return item;
  else if constexpr (std::is_same_v<W, bf16_t>) return bf16_bits_to_f32(item.bits);
  else return f16_bits_to_f32(item.bits);
}

template <class Fn>
void dispatch_weight(DType dtype, Fn fn) {
  switch (dtype) {
    case DType::kF32: fn.template operator()<float>(); break;
    case DType::kBF16: fn.template operator()<bf16_t>(); break;
    case DType::kF16: fn.template operator()<f16_t>(); break;
    case DType::kF64:
    case DType::kF8E4M3:
    case DType::kI8:
    case DType::kU8:
    case DType::kI16:
    case DType::kI32:
    case DType::kI64:
    case DType::kBool:
    default: IGNIS_CHECK(false);
  }
}

}  // namespace ignis::detail
