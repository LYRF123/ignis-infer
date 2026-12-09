#pragma once

#include <span>
#include <vector>
#include "ignis/core/buffer.h"

namespace ignis {

struct KvCacheConfig {
  int32_t num_layers = 0, num_blocks = 0, block_size = 16, num_kv_heads = 0, head_dim = 0;
  DType dtype = DType::kF32;                                      // CPU reference: F32 only
  int32_t index_dim = 0, index_group = 0;
  bool operator==(const KvCacheConfig&) const noexcept = default;
};
// One move-only buffer with [L][2][NB][BS][Hkv][D] followed by optional group keys.
class PagedKvCache {
 public:
  static Result<PagedKvCache> create(Allocator& alloc, const KvCacheConfig& cfg);
  // IGNIS_DEBUG_POISON: fill with quiet NaN so reads of never-written slots poison logits.
  const KvCacheConfig& config() const noexcept;
  TensorView k(int32_t layer) const;   // F32 [NB, BS, Hkv, D] contiguous; IGNIS_CHECK layer range
  TensorView v(int32_t layer) const;
  TensorView index_k(int32_t layer) const;  // F32 [NB, BS/index_group, index_dim]
  Result<int32_t> allocate_block();    // LIFO free list; fresh cache yields 0,1,2,…; empty → kResourceExhausted
  Status free_block(int32_t block);    // out of range / double free → kInvalidArgument
  int32_t num_free_blocks() const noexcept;
  size_t bytes() const noexcept;
  std::span<const uint8_t> slot_state() const noexcept { return slot_state_; }
 private:
  friend class LlamaFamilyModel;
  friend class Qwen4Model;
  size_t kv_bytes_ = 0;
  // Per-slot flags for committed KV and the current forward's scheduled writes.
  std::vector<uint8_t> slot_state_;
  KvCacheConfig cfg_; Buffer storage_; std::vector<int32_t> free_; std::vector<uint8_t> in_use_;
};

}  // namespace ignis
