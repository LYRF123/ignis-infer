#include "ignis/core/dtype.h"

#include <cstring>
#include <iterator>

namespace ignis {
namespace {
constexpr std::string_view kNames[] = {"F32", "F16", "BF16", "F64", "I8", "U8", "I16", "I32", "I64",
                                      "BOOL", "F8_E4M3"};

template <class Src, class Dst, class Convert>
void convert(const void* src, void* dst, size_t n, Convert fn) noexcept {
  const auto* input = static_cast<const std::byte*>(src);
  auto* output = static_cast<std::byte*>(dst);
  for (size_t i = 0; i < n; ++i) {
    Src item;
    std::memcpy(&item, input + i * sizeof(Src), sizeof(Src));
    const Dst value = fn(item);
    std::memcpy(output + i * sizeof(Dst), &value, sizeof(Dst));
  }
}
}  // namespace

static_assert(std::endian::native == std::endian::little);

std::string_view dtype_name(DType dtype) noexcept {
  const size_t index = static_cast<size_t>(dtype);
  return index < std::size(kNames) ? kNames[index] : "UNKNOWN";
}

Result<DType> dtype_from_name(std::string_view name) {
  for (size_t i = 0; i < std::size(kNames); ++i) {
    if (kNames[i] == name) return static_cast<DType>(i);
  }
  if (name.starts_with("F8_") || name == "U16" || name == "U32" || name == "U64" ||
      name == "C64") return unimplemented(str_cat("dtype ", name));
  return invalid_argument(str_cat("unknown dtype ", name));
}

// Adapted from PyTorch v2.6.0 c10/util/Float8_e4m3fn.h (BSD-3-Clause).
// See docs/qwen4/PYTORCH_LICENSE for the upstream copyright and license.
float f8e4m3_bits_to_f32(uint8_t bits) noexcept {
  const uint32_t word = static_cast<uint32_t>(bits) << 24;
  const uint32_t sign = word & 0x80000000U;
  const uint32_t magnitude = word & 0x7fffffffU;
  const int leading = std::countl_zero(magnitude);
  const int renorm_shift = leading > 4 ? leading - 4 : 0;
  const uint32_t nan_mask =
      (static_cast<int32_t>(magnitude + 0x01000000U) >> 8) & 0x7f800000U;
  const uint32_t zero_mask = static_cast<int32_t>(magnitude - 1U) >> 31;
  const uint32_t normalized = ((magnitude << renorm_shift) >> 4) +
                              (static_cast<uint32_t>(0x78 - renorm_shift) << 23);
  return std::bit_cast<float>(sign | ((normalized | nan_mask) & ~zero_mask));
}

uint8_t f32_to_f8e4m3_bits(float value) noexcept {
  constexpr uint32_t fp8_max = 1087U << 20;  // 480.0f would encode as NaN.
  constexpr uint32_t denorm_mask = 141U << 23;
  uint32_t bits = std::bit_cast<uint32_t>(value);
  const uint32_t sign = bits & 0x80000000U;
  bits ^= sign;

  uint8_t result;
  if (bits >= fp8_max) {
    result = 0x7f;
  } else if (bits < (121U << 23)) {
    // The float addition rounds to the spacing of FP8 subnormals.
    bits = std::bit_cast<uint32_t>(std::bit_cast<float>(bits) +
                                   std::bit_cast<float>(denorm_mask));
    result = static_cast<uint8_t>(bits - denorm_mask);
  } else {
    const uint32_t mantissa_odd = (bits >> 20) & 1U;
    bits += (static_cast<uint32_t>(7 - 127) << 23) + 0x7ffffU;
    bits += mantissa_odd;
    result = static_cast<uint8_t>(bits >> 20);
  }
  return static_cast<uint8_t>(result | (sign >> 24));
}

Status convert_to_f32(const void* src, DType dtype, float* dst, size_t n) noexcept {
  if (!dtype_is_float(dtype)) return invalid_argument("non-float dtype");
  if (n == 0) return {};
  if (!src || !dst || n > SIZE_MAX / dtype_size(dtype) || n > SIZE_MAX / sizeof(float)) {
    return invalid_argument("invalid buffer");
  }
  switch (dtype) {
    case DType::kF32: std::memmove(dst, src, n * sizeof(float)); break;
    case DType::kBF16: convert<uint16_t, float>(src, dst, n, bf16_bits_to_f32); break;
    case DType::kF16: convert<uint16_t, float>(src, dst, n, f16_bits_to_f32); break;
    case DType::kF8E4M3: convert<uint8_t, float>(src, dst, n, f8e4m3_bits_to_f32); break;
    case DType::kF64:
      convert<double, float>(src, dst, n, [](double value) { return static_cast<float>(value); });
      break;
    case DType::kI8:
    case DType::kU8:
    case DType::kI16:
    case DType::kI32:
    case DType::kI64:
    case DType::kBool: return invalid_argument("non-float dtype");
  }
  return {};
}

Status convert_from_f32(const float* src, DType dtype, void* dst, size_t n) noexcept {
  if (!dtype_is_float(dtype)) return invalid_argument("non-float dtype");
  if (n == 0) return {};
  if (!src || !dst || n > SIZE_MAX / dtype_size(dtype) || n > SIZE_MAX / sizeof(float)) {
    return invalid_argument("invalid buffer");
  }
  switch (dtype) {
    case DType::kF32: std::memmove(dst, src, n * sizeof(float)); break;
    case DType::kBF16: convert<float, uint16_t>(src, dst, n, f32_to_bf16_bits); break;
    case DType::kF16: convert<float, uint16_t>(src, dst, n, f32_to_f16_bits); break;
    case DType::kF8E4M3: convert<float, uint8_t>(src, dst, n, f32_to_f8e4m3_bits); break;
    case DType::kF64: convert<float, double>(src, dst, n, [](float value) { return value; }); break;
    case DType::kI8:
    case DType::kU8:
    case DType::kI16:
    case DType::kI32:
    case DType::kI64:
    case DType::kBool: return invalid_argument("non-float dtype");
  }
  return {};
}

}  // namespace ignis
