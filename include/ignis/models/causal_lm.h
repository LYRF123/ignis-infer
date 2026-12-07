#pragma once

#include "ignis/backend/attention_metadata.h"
#include "ignis/backend/paged_kv_cache.h"
#include "ignis/core/arena.h"
#include "ignis/models/model_config.h"

namespace ignis {

struct RuntimeLimits { int32_t max_num_tokens = 512; int32_t max_num_seqs = 4; int32_t max_seq_len = 2048; };
struct ForwardBatch {
  TensorView token_ids;          // I32 [T]
  AttentionMetadata attn;
  TensorView logits_indices;     // I32 [L], rows in [0,T), output order; 1 <= L <= T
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
};

}  // namespace ignis
