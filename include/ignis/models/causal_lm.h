#pragma once

#include <memory>

#include "ignis/backend/attention_metadata.h"
#include "ignis/backend/paged_kv_cache.h"
#include "ignis/core/arena.h"
#include "ignis/models/model_config.h"

namespace ignis {

struct RuntimeLimits { int32_t max_num_tokens = 512; int32_t max_num_seqs = 4; int32_t max_seq_len = 2048; };
class SequenceStateStore {
 public:
  virtual ~SequenceStateStore() = default;
  virtual int32_t num_slots() const noexcept = 0;
  virtual size_t bytes() const noexcept = 0;
  virtual Result<int32_t> acquire() = 0;
  virtual Status release(int32_t slot) = 0;
  virtual Status reset(int32_t slot) = 0;
  virtual int64_t tokens(int32_t slot) const noexcept = 0;
  virtual bool poisoned(int32_t slot) const noexcept = 0;
  virtual const void* owner() const noexcept = 0;
};

struct ForwardBatch {
  TensorView token_ids;          // I32 [T]
  AttentionMetadata attn;
  TensorView logits_indices;     // I32 [L], rows in [0,T), output order; 1 <= L <= T
  SequenceStateStore* state = nullptr;
  TensorView state_slots = {};  // I32 [B]
};
class CausalLM {
 public:
  virtual ~CausalLM() = default;
  virtual const ModelConfig& config() const noexcept = 0;
  virtual const RuntimeLimits& limits() const noexcept = 0;
  // Free bytes required after the current mark, including initial alignment padding.
  virtual size_t arena_bytes() const noexcept = 0;
  // logits_out F32 [L,V] contiguous (caller-owned). ZERO heap allocations on the success path.
  // All scratch from `arena`; arena restored to entry mark on return (ArenaScope).
  // T>max_num_tokens or B>max_num_seqs → kInvalidArgument; any seq_len>max_seq_len → kOutOfRange.
  virtual Status forward(const ForwardBatch& batch, PagedKvCache& kv, Arena& arena,
                         const TensorView& logits_out) = 0;

 private:
  friend class Generator;
  // Existing model implementations can use the ordinary logits-producing forward.
  virtual Status prefill_kv(const ForwardBatch& batch, PagedKvCache& kv, Arena& arena,
                            const TensorView& fallback_logits) {
    return forward(batch, kv, arena, fallback_logits);
  }

 public:
  virtual KvCacheConfig kv_cache_config(int32_t num_blocks, int32_t block_size) const noexcept {
    const auto& cfg = config();
    return {static_cast<int32_t>(cfg.num_hidden_layers), num_blocks, block_size,
            static_cast<int32_t>(cfg.num_key_value_heads), static_cast<int32_t>(cfg.head_dim)};
  }
  virtual int32_t kv_block_multiple() const noexcept { return 1; }
  virtual Result<std::unique_ptr<SequenceStateStore>> create_state_store(int32_t, Allocator&) const {
    return std::unique_ptr<SequenceStateStore>{};
  }
};

}  // namespace ignis
