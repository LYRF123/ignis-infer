#include <cmath>

#include <gtest/gtest.h>

#include "ignis/core/dtype.h"

namespace ignis {
namespace {

TEST(DType, AllBitPatternsRoundTrip) {
  for (uint32_t i = 0; i < 65536; ++i) {
    const auto bits = static_cast<uint16_t>(i);
    const float half = f16_bits_to_f32(bits);
    const auto h = f32_to_f16_bits(half);
    if (std::isnan(half)) ASSERT_TRUE(std::isnan(f16_bits_to_f32(h))) << i;
    else ASSERT_EQ(h, bits) << i;
    const float bf = bf16_bits_to_f32(bits);
    const auto b = f32_to_bf16_bits(bf);
    if (std::isnan(bf)) ASSERT_TRUE(std::isnan(bf16_bits_to_f32(b))) << i;
    else ASSERT_EQ(b, bits) << i;
  }
}
TEST(DType, RoundingBoundaries) {
  EXPECT_EQ(f32_to_f16_bits(65504.0f), 0x7bff);
  EXPECT_EQ(f32_to_f16_bits(65520.0f), 0x7c00);
  EXPECT_EQ(f32_to_f16_bits(0x1p-24f), 0x0001);
  EXPECT_EQ(f32_to_f16_bits(0x1p-25f), 0x0000);
  EXPECT_EQ(f32_to_f16_bits(0x1.8p-24f), 0x0002);
  EXPECT_EQ(f32_to_f16_bits(-0.0f), 0x8000);
  EXPECT_EQ(f32_to_bf16_bits(std::bit_cast<float>(0x3f808000u)), 0x3f80);
  EXPECT_EQ(f32_to_bf16_bits(std::bit_cast<float>(0x3f818000u)), 0x3f82);
  EXPECT_EQ(f32_to_bf16_bits(std::bit_cast<float>(0x7f7fffffu)), 0x7f80);
  EXPECT_EQ(f32_to_bf16_bits(std::bit_cast<float>(0x7f800001u)), 0x7fc0);
}

}  // namespace
}  // namespace ignis
