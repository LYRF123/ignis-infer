#pragma once

#include "ignis/backend/qwen4_ops.h"
#include "ignis/core/arena.h"
#include "ignis/models/qwen4_config.h"

namespace ignis::detail {

struct Qwen4ForwardPlan {
  size_t persistent_bytes = 0;
  size_t temporary_bytes = 0;
  size_t total_bytes = 0;

  static Result<Qwen4ForwardPlan> create(const Qwen4TextConfig& cfg, const Qwen4Ops& ops,
                                         int32_t tokens, int32_t logits, int32_t max_seq_len);
  Result<void*> allocate(Arena& arena) const;
};

class Qwen4Scratch {
 public:
  Qwen4Scratch(void* base, size_t bytes)
      : base_(static_cast<std::byte*>(base)), capacity_(bytes) {}
  TensorView tensor(Shape shape, DType dtype = DType::kF32);

 private:
  std::byte* base_;
  size_t capacity_;
  size_t used_ = 0;
};

}  // namespace ignis::detail
