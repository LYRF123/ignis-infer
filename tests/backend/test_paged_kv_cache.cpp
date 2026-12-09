#include <cmath>

#include "ignis/backend/paged_kv_cache.h"
#include "support/test_env.h"

namespace ignis::test {
namespace {

TEST(PagedKvCache, LayoutExhaustionAndLifo) {
  const KvCacheConfig config{2, 3, 4, 2, 6};
  auto cache = PagedKvCache::create(CpuAllocator::global(), config).value();
  EXPECT_EQ(cache.bytes(), 2 * 2 * 3 * 4 * 2 * 6 * sizeof(float));
  EXPECT_EQ(cache.k(0).shape(), (Shape{3, 4, 2, 6}));
  EXPECT_EQ(cache.v(1).shape(), cache.k(0).shape());
  EXPECT_EQ(cache.v(0).data_as<float>() - cache.k(0).data_as<float>(), 3 * 4 * 2 * 6);
#if defined(IGNIS_DEBUG_POISON)
  EXPECT_TRUE(std::isnan(cache.k(0).data_as<float>()[0]));
  EXPECT_TRUE(std::isnan(cache.v(1).data_as<float>()[143]));
#endif
  EXPECT_EQ(cache.allocate_block().value(), 0);
  EXPECT_EQ(cache.allocate_block().value(), 1);
  EXPECT_EQ(cache.allocate_block().value(), 2);
  EXPECT_EQ(cache.allocate_block().status().code(), StatusCode::kResourceExhausted);
  EXPECT_TRUE(cache.free_block(1).ok());
  EXPECT_EQ(cache.free_block(1).code(), StatusCode::kInvalidArgument);
  EXPECT_TRUE(cache.free_block(0).ok());
  EXPECT_EQ(cache.num_free_blocks(), 2);
  EXPECT_EQ(cache.allocate_block().value(), 0);
  EXPECT_EQ(cache.allocate_block().value(), 1);
  EXPECT_EQ(cache.free_block(3).code(), StatusCode::kInvalidArgument);
}

TEST(PagedKvCache, IndexRegionAppendsWithoutMovingKv) {
  auto& alloc = CpuAllocator::global();
  auto unindexed = PagedKvCache::create(alloc, {2, 3, 8, 2, 6}).value();
  KvCacheConfig cfg{2, 3, 8, 2, 6, DType::kF32, 7, 4};
  auto indexed = PagedKvCache::create(alloc, cfg).value();
  EXPECT_EQ(indexed.index_k(0).shape(), (Shape{3, 2, 7}));
  EXPECT_FALSE(unindexed.index_k(0).defined());
  EXPECT_EQ(indexed.bytes(), unindexed.bytes() + 2 * 3 * 2 * 7 * sizeof(float));
  EXPECT_EQ(indexed.v(1).data_as<float>() - indexed.k(0).data_as<float>(),
            unindexed.v(1).data_as<float>() - unindexed.k(0).data_as<float>());
  EXPECT_EQ(indexed.index_k(0).data_as<float>() - indexed.k(0).data_as<float>(),
            static_cast<ptrdiff_t>(unindexed.bytes() / sizeof(float)));
  EXPECT_EQ(indexed.index_k(1).data_as<float>() - indexed.index_k(0).data_as<float>(), 42);
  cfg.block_size = 6;
  EXPECT_EQ(PagedKvCache::create(alloc, cfg).status().code(), StatusCode::kInvalidArgument);
  cfg.index_dim = 0;
  EXPECT_EQ(PagedKvCache::create(alloc, cfg).status().code(), StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace ignis::test
