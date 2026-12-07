#include <gtest/gtest.h>

#include "ignis/core/logging.h"

namespace ignis {
namespace {

TEST(Logging, ParseAndFormat) {
  EXPECT_EQ(parse_log_level("trace").value(), LogLevel::kTrace);
  EXPECT_EQ(parse_log_level("warn").value(), LogLevel::kWarn);
  EXPECT_EQ(parse_log_level("unknown").status().code(), StatusCode::kInvalidArgument);
  const auto level = log_level();
  set_log_level(LogLevel::kWarn);
  testing::internal::CaptureStderr();
  IGNIS_LOG(kDebug, "hidden");
  log_message(LogLevel::kWarn, "/some/path/model.cpp", 42, "shown");
  const auto logged = testing::internal::GetCapturedStderr();
  set_log_level(level);
  EXPECT_NE(logged.find("[W "), std::string::npos);
  EXPECT_NE(logged.find("Z "), std::string::npos);
  EXPECT_NE(logged.find(" model.cpp:42] shown\n"), std::string::npos);
  EXPECT_EQ(logged.find("hidden"), std::string::npos);
}

}  // namespace
}  // namespace ignis
