#include <cmath>
#include <limits>

#include "support/test_env.h"

namespace ignis::test {
namespace {

TEST(DTypeF8, SafetensorsNameAndKnownCodes) {
  static_assert(static_cast<uint8_t>(DType::kBool) == 9);
  static_assert(static_cast<uint8_t>(DType::kF8E4M3) == 10);
  static_assert(dtype_is_float(DType::kF8E4M3) && !dtype_is_float(DType::kBool));
  static_assert(dtype_size(DType::kF8E4M3) == 1);
  EXPECT_EQ(dtype_from_name("F8_E4M3").value(), DType::kF8E4M3);
  EXPECT_EQ(dtype_name(DType::kF8E4M3), "F8_E4M3");
  EXPECT_EQ(f8e4m3_bits_to_f32(0x38), 1.f);
  EXPECT_EQ(f8e4m3_bits_to_f32(0x7e), 448.f);
  EXPECT_EQ(f8e4m3_bits_to_f32(0x01), 0x1p-9f);
  EXPECT_EQ(f8e4m3_bits_to_f32(0x08), 0x1p-6f);
  EXPECT_EQ(std::bit_cast<uint32_t>(f8e4m3_bits_to_f32(0x80)), 0x80000000U);
  EXPECT_EQ(std::bit_cast<uint32_t>(f8e4m3_bits_to_f32(0x7f)), 0x7ff00000U);
  EXPECT_EQ(std::bit_cast<uint32_t>(f8e4m3_bits_to_f32(0xff)), 0xfff00000U);
}

TEST(DTypeF8, AllEncodingsRoundTrip) {
  std::array<f8e4m3_t, 256> encoded, roundtrip;
  std::array<float, 256> decoded;
  for (size_t i = 0; i < encoded.size(); ++i) encoded[i].bits = static_cast<uint8_t>(i);
  ASSERT_TRUE(convert_to_f32(encoded.data(), DType::kF8E4M3, decoded.data(), decoded.size()).ok());
  ASSERT_TRUE(
      convert_from_f32(decoded.data(), DType::kF8E4M3, roundtrip.data(), decoded.size()).ok());
  for (size_t i = 0; i < encoded.size(); ++i) {
    const int exponent = (i >> 3) & 15;
    const int mantissa = i & 7;
    const float sign = i < 128 ? 1.f : -1.f;
    if ((i & 127) == 127) {
      EXPECT_TRUE(std::isnan(decoded[i])) << i;
    } else {
      const auto expected = exponent ? std::ldexp(1.f + mantissa / 8.f, exponent - 7)
                                     : std::ldexp(static_cast<float>(mantissa), -9);
      EXPECT_EQ(std::bit_cast<uint32_t>(decoded[i]), std::bit_cast<uint32_t>(sign * expected)) << i;
    }
    EXPECT_EQ(roundtrip[i].bits, encoded[i].bits) << i;
  }
}

TEST(DTypeF8, RoundsTiesToEvenAndPreservesSign) {
  EXPECT_EQ(f32_to_f8e4m3_bits(464.f), 0x7e);
  EXPECT_EQ(f32_to_f8e4m3_bits(std::nextafter(464.f, 480.f)), 0x7f);
  EXPECT_EQ(f32_to_f8e4m3_bits(480.f), 0x7f);
  EXPECT_EQ(f32_to_f8e4m3_bits(-480.f), 0xff);
  EXPECT_EQ(f32_to_f8e4m3_bits(std::numeric_limits<float>::infinity()), 0x7f);
  EXPECT_EQ(f32_to_f8e4m3_bits(0x1p-10f), 0);
  EXPECT_EQ(f32_to_f8e4m3_bits(-0x1p-10f), 0x80);
  EXPECT_EQ(f32_to_f8e4m3_bits(std::nextafter(0x1p-10f, 1.f)), 1);
  EXPECT_EQ(f32_to_f8e4m3_bits(0x1.8p-9f), 2);
  EXPECT_EQ(f32_to_f8e4m3_bits(0x1.ep-7f), 8);
}

}  // namespace
}  // namespace ignis::test
