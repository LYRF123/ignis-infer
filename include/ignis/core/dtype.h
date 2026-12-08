#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>

#include "ignis/core/result.h"

namespace ignis {

enum class DType : uint8_t { kF32, kF16, kBF16, kF64, kI8, kU8, kI16, kI32, kI64, kBool, kF8E4M3 };

constexpr size_t dtype_size(DType dtype) noexcept {
  switch (dtype) {
    case DType::kI8:
    case DType::kU8:
    case DType::kF8E4M3:
    case DType::kBool: return 1;
    case DType::kF16:
    case DType::kBF16:
    case DType::kI16: return 2;
    case DType::kF32:
    case DType::kI32: return 4;
    case DType::kF64:
    case DType::kI64: return 8;
  }
  return 0;
}

std::string_view dtype_name(DType dtype) noexcept;
Result<DType> dtype_from_name(std::string_view name);

constexpr bool dtype_is_float(DType dtype) noexcept {
  return dtype == DType::kF32 || dtype == DType::kF16 || dtype == DType::kBF16 ||
         dtype == DType::kF64 || dtype == DType::kF8E4M3;
}

struct f16_t { uint16_t bits; };
struct bf16_t { uint16_t bits; };
struct f8e4m3_t { uint8_t bits; };

template <class T> struct DTypeOf;
template <> struct DTypeOf<float> { static constexpr DType value = DType::kF32; };
template <> struct DTypeOf<double> { static constexpr DType value = DType::kF64; };
template <> struct DTypeOf<int8_t> { static constexpr DType value = DType::kI8; };
template <> struct DTypeOf<uint8_t> { static constexpr DType value = DType::kU8; };
template <> struct DTypeOf<int16_t> { static constexpr DType value = DType::kI16; };
template <> struct DTypeOf<int32_t> { static constexpr DType value = DType::kI32; };
template <> struct DTypeOf<int64_t> { static constexpr DType value = DType::kI64; };
template <> struct DTypeOf<bool> { static constexpr DType value = DType::kBool; };
template <> struct DTypeOf<f16_t> { static constexpr DType value = DType::kF16; };
template <> struct DTypeOf<bf16_t> { static constexpr DType value = DType::kBF16; };
template <> struct DTypeOf<f8e4m3_t> { static constexpr DType value = DType::kF8E4M3; };
template <class T> inline constexpr DType dtype_of_v = DTypeOf<T>::value;

inline float bf16_bits_to_f32(uint16_t b) noexcept {
  return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_bf16_bits(float f) noexcept {
  const uint32_t bits = std::bit_cast<uint32_t>(f);
  if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
  return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
  const uint32_t exponent = (h >> 10) & 31U;
  uint32_t mantissa = h & 1023U;
  if (exponent == 0) {
    if (mantissa == 0) return std::bit_cast<float>(sign);
    uint32_t normal_exponent = 113;
    while ((mantissa & 1024U) == 0) {
      mantissa <<= 1;
      --normal_exponent;
    }
    return std::bit_cast<float>(sign | (normal_exponent << 23) | ((mantissa & 1023U) << 13));
  }
  return std::bit_cast<float>(sign | ((exponent == 31 ? 255 : exponent + 112) << 23) |
                              (mantissa << 13));
}

inline uint16_t f32_to_f16_bits(float f) noexcept {
  const uint32_t bits = std::bit_cast<uint32_t>(f);
  const uint32_t sign = (bits >> 16) & 0x8000U;
  const uint32_t mag = bits & 0x7fffffffU;
  if (mag >= 0x477ff000U) {
    return static_cast<uint16_t>(sign | (mag > 0x7f800000U ? 0x7e00U : 0x7c00U));
  }
  if (mag >= 0x38800000U) {
    const uint32_t rounded = mag + 0xfffU + ((mag >> 13) & 1U);
    return static_cast<uint16_t>(sign | ((rounded - 0x38000000U) >> 13));
  }
  if (mag < 0x33000000U) return static_cast<uint16_t>(sign);
  const unsigned shift = 126U - (mag >> 23);
  const uint32_t significand = (mag & 0x7fffffU) | 0x800000U;
  const uint32_t whole = significand >> shift;
  const uint32_t rounded = (significand + ((1U << (shift - 1)) - 1U) + (whole & 1U)) >> shift;
  return static_cast<uint16_t>(sign | rounded);
}

float f8e4m3_bits_to_f32(uint8_t bits) noexcept;
uint8_t f32_to_f8e4m3_bits(float value) noexcept;

Status convert_to_f32(const void* src, DType src_dtype, float* dst, size_t n) noexcept;
Status convert_from_f32(const float* src, DType dst_dtype, void* dst, size_t n) noexcept;

}  // namespace ignis
