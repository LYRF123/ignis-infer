#include "ignis/core/arena.h"
#include "support/test_env.h"

namespace ignis::test {
namespace {

TEST(Allocator, AlignedAndTracked) {
  CpuAllocator alloc;
  auto a = Buffer::allocate(alloc, 13, 64).value();
  auto b = Buffer::allocate(alloc, 37, 4096).value();
  EXPECT_EQ(reinterpret_cast<uintptr_t>(a.data()) % 64, 0u);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(b.data()) % 4096, 0u);
  EXPECT_EQ(alloc.bytes_in_use(), 50u);
  EXPECT_EQ(alloc.peak_bytes(), 50u);
  auto moved = std::move(b);
  EXPECT_EQ(b.data(), nullptr);
  EXPECT_EQ(moved.size(), 37u);
  moved.reset();
  EXPECT_EQ(alloc.bytes_in_use(), 13u);
}
TEST(Arena, MarkerScopeAndHighWater) {
  auto arena = Arena::create(CpuAllocator::global(), 128).value();
  ASSERT_TRUE(arena.allocate(20).ok());
  const auto mark = arena.mark();
  {
    ArenaScope scope(arena);
    ASSERT_TRUE(arena.allocate(30).ok());
    EXPECT_EQ(arena.used(), 94u);
    EXPECT_EQ(arena.allocate(1).status().code(), StatusCode::kResourceExhausted);
  }
  EXPECT_EQ(arena.used(), mark.offset);
  EXPECT_EQ(arena.high_water(), 94u);
  arena.reset();
  EXPECT_EQ(arena.used(), 0u);
}
#if defined(__SANITIZE_ADDRESS__)
TEST(ArenaDeathTest, ResetPoisonsView) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  auto arena = Arena::create(CpuAllocator::global(), 128).value();
  const auto x = arena.allocate_tensor(DType::kF32, {16}).value();
  x.data_as<float>()[0] = 1.0f;
  arena.reset();
  EXPECT_DEATH({
    const volatile float* data = x.data_as<float>();
    const float observed = *data;
    (void)observed;
  }, "use-after-poison");
}
#endif

}  // namespace
}  // namespace ignis::test
