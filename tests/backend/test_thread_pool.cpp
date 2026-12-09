#include <array>

#include "backend/cpu_ref/thread_pool.h"
#include "support/test_env.h"

namespace ignis::test {
namespace {

TEST(ThreadPool, StaticRangesAndEmptyDispatch) {
  for (const auto count : {1, 2, 4, 7}) {
    detail::ThreadPool pool(count);
    ASSERT_EQ(pool.size(), count);
    std::array<int32_t, 29> ranges{};
    ASSERT_TRUE(pool.parallel_for(ranges.size(), [&](int64_t first, int64_t last) {
      for (auto i = first; i < last; ++i) ranges[i] = static_cast<int32_t>(first + 1);
    }).ok());
    int32_t first = 0;
    for (int32_t worker = 0; worker < count; ++worker) {
      const auto n = 29 / count + (worker < 29 % count);
      for (int32_t i = 0; i < n; ++i) EXPECT_EQ(ranges[first + i], first + 1);
      first += n;
    }
    bool called = false;
    EXPECT_TRUE(pool.parallel_for(0, [&](int64_t, int64_t) { called = true; }).ok());
    EXPECT_FALSE(called);
    EXPECT_EQ(pool.parallel_for(-1, [](int64_t, int64_t) {}).code(), StatusCode::kInvalidArgument);
  }
}

TEST(ThreadPool, RecursiveDispatchReturnsFailedPrecondition) {
  detail::ThreadPool pool(4);
  std::array<StatusCode, 4> status{};
  ASSERT_TRUE(pool.parallel_for(4, [&](int64_t first, int64_t last) {
    for (auto i = first; i < last; ++i) {
      status[i] = pool.parallel_for(4, [](int64_t, int64_t) {}).code();
    }
  }).ok());
  for (const auto code : status) EXPECT_EQ(code, StatusCode::kFailedPrecondition);
}

}  // namespace
}  // namespace ignis::test
