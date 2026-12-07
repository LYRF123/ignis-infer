#include <limits>

#include "ignis/models/quant.h"
#include "support/test_env.h"

namespace ignis::test {
namespace {

TEST(BlockFp8, RaggedGridAndRowDequantization) {
  std::vector<f8e4m3_t> bytes(200 * 300, {0x38});
  std::array<float, 6> scales{1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
  BlockFp8Weight weight{view(bytes.data(), {200, 300}), view(scales.data(), {2, 3})};
  ASSERT_TRUE(validate_block_fp8(weight).ok());
  EXPECT_EQ(weight.dequant(199, 299), 6.);
  EXPECT_EQ(weight.dequant(127, 299), 3.);
  EXPECT_EQ(weight.dequant(128, 127), 4.);
  std::array<float, 600> rows{};
  auto out = view(rows.data(), {2, 300});
  const auto status = dequantize_block_fp8_rows(weight, 127, 129, out);
  ASSERT_TRUE(status.ok()) << status;
  EXPECT_EQ(rows.front(), 1.f);
  EXPECT_EQ(rows[299], 3.f);
  EXPECT_EQ(rows[300], 4.f);
  EXPECT_EQ(rows.back(), 6.f);
  EXPECT_EQ(dequantize_block_fp8_rows(weight, 199, 201, out).code(), StatusCode::kOutOfRange);
  EXPECT_EQ(dequantize_block_fp8_rows(weight, 0, 1, out).code(), StatusCode::kInvalidArgument);
  weight.scale_inv = view(scales.data(), {3, 2});
  EXPECT_EQ(validate_block_fp8(weight).code(), StatusCode::kInvalidArgument);
}

TEST(BlockFp8, RejectsNonPositiveAndNonFiniteScales) {
  std::array<f8e4m3_t, 1> q{{{0x38}}};
  float scale = 1.f;
  BlockFp8Weight weight{view(q.data(), {1, 1}), view(&scale, {1, 1})};
  for (const auto value :
       {0.f, -0.f, -1.f, std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
    scale = value;
    EXPECT_EQ(validate_block_fp8(weight).code(), StatusCode::kDataLoss);
  }
}

}  // namespace
}  // namespace ignis::test
