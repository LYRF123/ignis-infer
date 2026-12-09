#include "ignis/backend/paged_kv_cache.h"

#include <algorithm>
#include <limits>

namespace ignis {

Result<PagedKvCache> PagedKvCache::create(Allocator& alloc, const KvCacheConfig& cfg) {
  if (alloc.device() != Device::cpu() || cfg.dtype != DType::kF32) {
    return unimplemented("M0 KV cache requires CPU F32");
  }
  if (cfg.num_layers <= 0 || cfg.num_blocks <= 0 || cfg.block_size <= 0 ||
      cfg.num_kv_heads <= 0 || cfg.head_dim <= 0 ||
      cfg.index_dim < 0 || cfg.index_group < 0 ||
      (cfg.index_dim == 0) != (cfg.index_group == 0) ||
      (cfg.index_group != 0 && cfg.block_size % cfg.index_group != 0) ||
      int64_t{cfg.num_blocks} * cfg.block_size > int64_t{INT32_MAX} + 1) {
    return invalid_argument("invalid KV cache dimensions or slot range");
  }
  const int64_t dims[] = {cfg.num_layers, 2, cfg.num_blocks, cfg.block_size, cfg.num_kv_heads,
                          cfg.head_dim};
  IGNIS_ASSIGN_OR_RETURN(auto shape, Shape::from_dims(dims));
  if (static_cast<uint64_t>(shape.numel()) > INT64_MAX / sizeof(float)) {
    return invalid_argument("KV cache size overflow");
  }
  PagedKvCache cache;
  cache.cfg_ = cfg;
  cache.kv_bytes_ = static_cast<size_t>(shape.numel()) * sizeof(float);
  size_t index_bytes = 0;
  if (cfg.index_dim != 0) {
    const int64_t index_dims[] = {cfg.num_layers, cfg.num_blocks,
                                 cfg.block_size / cfg.index_group, cfg.index_dim};
    IGNIS_ASSIGN_OR_RETURN(auto index_shape, Shape::from_dims(index_dims));
    if (static_cast<uint64_t>(index_shape.numel()) > (static_cast<size_t>(INT64_MAX) - cache.kv_bytes_) / sizeof(float)) {
      return invalid_argument("KV index cache size overflow");
    }
    index_bytes = static_cast<size_t>(index_shape.numel()) * sizeof(float);
  }
  IGNIS_ASSIGN_OR_RETURN(cache.storage_, Buffer::allocate(alloc, cache.kv_bytes_ + index_bytes));
  cache.free_.reserve(cfg.num_blocks);
  cache.in_use_.resize(cfg.num_blocks, 0);
  cache.slot_state_.resize(static_cast<size_t>(cfg.num_blocks) * cfg.block_size);
  for (int32_t i = cfg.num_blocks; i > 0; --i) cache.free_.push_back(i - 1);
#if defined(IGNIS_DEBUG_POISON)
  std::fill_n(static_cast<float*>(cache.storage_.data()), cache.bytes() / sizeof(float),
              std::numeric_limits<float>::quiet_NaN());
#endif
  return cache;
}

const KvCacheConfig& PagedKvCache::config() const noexcept { return cfg_; }
TensorView PagedKvCache::k(int32_t layer) const {
  IGNIS_CHECK(layer >= 0 && layer < cfg_.num_layers);
  const Shape shape{cfg_.num_blocks, cfg_.block_size, cfg_.num_kv_heads, cfg_.head_dim};
  return storage_.view(cfg_.dtype, shape, size_t{2} * layer * shape.numel() * sizeof(float)).value();
}
TensorView PagedKvCache::v(int32_t layer) const {
  IGNIS_CHECK(layer >= 0 && layer < cfg_.num_layers);
  const Shape shape{cfg_.num_blocks, cfg_.block_size, cfg_.num_kv_heads, cfg_.head_dim};
  return storage_.view(cfg_.dtype, shape, (size_t{2} * layer + 1) * shape.numel() * sizeof(float)).value();
}
TensorView PagedKvCache::index_k(int32_t layer) const {
  IGNIS_CHECK(layer >= 0 && layer < cfg_.num_layers);
  if (!cfg_.index_dim) return {};
  const Shape shape{cfg_.num_blocks, cfg_.block_size / cfg_.index_group, cfg_.index_dim};
  return storage_.view(DType::kF32, shape, kv_bytes_ + layer * shape.numel() * sizeof(float)).value();
}
Result<int32_t> PagedKvCache::allocate_block() {
  if (free_.empty()) return resource_exhausted("no KV blocks available");
  const auto block = free_.back();
  free_.pop_back();
  std::fill_n(slot_state_.data() + static_cast<size_t>(block) * cfg_.block_size,
              cfg_.block_size, uint8_t{0});
  in_use_[block] = 1;
  return block;
}
Status PagedKvCache::free_block(int32_t block) {
  if (block < 0 || block >= cfg_.num_blocks || !in_use_[block]) {
    return invalid_argument("invalid or already freed KV block");
  }
#if defined(IGNIS_DEBUG_POISON)
  for (int32_t layer = 0; layer < cfg_.num_layers; ++layer) {
    const int64_t count = int64_t{cfg_.block_size} * cfg_.num_kv_heads * cfg_.head_dim;
    std::fill_n(k(layer).data_as<float>() + block * count, count,
                std::numeric_limits<float>::quiet_NaN());
    std::fill_n(v(layer).data_as<float>() + block * count, count,
                std::numeric_limits<float>::quiet_NaN());
    if (cfg_.index_dim) {
      const auto index = index_k(layer);
      std::fill_n(index.data_as<float>() + block * index.stride(0), index.stride(0),
                  std::numeric_limits<float>::quiet_NaN());
    }
  }
#endif
  std::fill_n(slot_state_.data() + static_cast<size_t>(block) * cfg_.block_size,
              cfg_.block_size, uint8_t{0});
  in_use_[block] = 0;
  free_.push_back(block);
  return {};
}
int32_t PagedKvCache::num_free_blocks() const noexcept { return static_cast<int32_t>(free_.size()); }
size_t PagedKvCache::bytes() const noexcept { return storage_.size(); }

}  // namespace ignis
