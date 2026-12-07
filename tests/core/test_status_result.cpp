#include <memory>

#include <gtest/gtest.h>

#include "ignis/core/result.h"

namespace ignis {
namespace {

Status check_status(bool success) {
  IGNIS_RETURN_IF_ERROR(success ? Status() : not_found("missing"));
  return {};
}
Result<int> check_result(bool success) {
  IGNIS_ASSIGN_OR_RETURN(auto value, success ? Result<int>(41) : Result<int>(data_loss("invalid")));
  return value + 1;
}

TEST(Status, CodesAndContext) {
  Status ok;
  EXPECT_EQ(ok.to_string(), "OK");
  EXPECT_EQ(ok.with_context("ignored"), Status());
  auto err = not_found("weight");
  EXPECT_EQ(err.code(), StatusCode::kNotFound);
  EXPECT_EQ(err.with_context("load").message(), "load: weight");
  EXPECT_EQ(err.to_string(), "NOT_FOUND: load: weight");
}

TEST(Result, ValuesErrorsAndMoveOnly) {
  Result<std::unique_ptr<int>> ptr(std::make_unique<int>(3));
  ASSERT_TRUE(ptr.ok());
  auto value = std::move(ptr).value();
  EXPECT_EQ(*value, 3);
  EXPECT_EQ(check_result(true).value(), 42);
  EXPECT_EQ(check_result(false).status().code(), StatusCode::kDataLoss);
  EXPECT_TRUE(check_status(true).ok());
  EXPECT_EQ(check_status(false).code(), StatusCode::kNotFound);
}
TEST(ResultDeathTest, InvalidAccessAndCheck) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(IGNIS_CHECK(false), "Check failed");
  EXPECT_DEATH((void)check_result(false).value(), "Check failed");
}

}  // namespace
}  // namespace ignis
