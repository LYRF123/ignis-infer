#include "support/test_env.h"

namespace ignis::test {
namespace {

TEST(Shape, ScalarBoundsAndOverflow) {
  const int64_t overflow[] = {INT64_MAX, 2};
  const int64_t negative[] = {2, -1};
  EXPECT_EQ(Shape().numel(), 1);
  EXPECT_EQ(Shape({2, 0, 4}).numel(), 0);
  EXPECT_EQ(Shape({2, 3}).dim(-1), 3);
  EXPECT_EQ(Shape::from_dims(overflow).status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(Shape::from_dims(negative).status().code(), StatusCode::kInvalidArgument);
}

TEST(TensorView, AlignmentStridesAndReshape) {
  alignas(64) float data[12]{};
  auto tensor = view(data, {3, 4});
  auto slice = tensor.slice(-1, 1, 4).value();
  EXPECT_EQ(slice.data(), data + 1);
  EXPECT_EQ(slice.stride(0), 4);
  EXPECT_FALSE(slice.is_contiguous());
  EXPECT_FALSE(slice.reshape({9}).ok());
  auto selected = tensor.select(0, 1).value();
  EXPECT_EQ(selected.data(), data + 4);
  EXPECT_EQ(selected.reshape({2, 2})->stride(0), 2);
  EXPECT_EQ(TensorView::make(reinterpret_cast<char*>(data) + 1, DType::kF32, {2}).status().code(),
            StatusCode::kInvalidArgument);
}

TEST(TensorViewDeathTest, TypeCheck) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  float data = 1;
  const auto tensor = view(&data, {});
  EXPECT_DEATH((void)tensor.data_as<int32_t>(), "Check failed");
}
}  // namespace
}  // namespace ignis::test
