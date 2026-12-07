#include "ignis/core/dtype.h"

#include <cstring>
#include <iterator>

namespace ignis {
namespace {
constexpr std::string_view kNames[] = {"F32", "F16", "BF16", "F64", "I8", "U8", "I16", "I32", "I64", "BOOL"};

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
    case DType::kF64:
      convert<double, float>(src, dst, n, [](double value) { return static_cast<float>(value); });
      break;
    default: return invalid_argument("non-float dtype");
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
    case DType::kF64: convert<float, double>(src, dst, n, [](float value) { return value; }); break;
    default: return invalid_argument("non-float dtype");
  }
  return {};
}

}  // namespace ignis
