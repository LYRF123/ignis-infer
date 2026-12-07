#pragma once

#include "ignis/backend/backend.h"
#include "ignis/models/causal_lm.h"

namespace ignis::detail {

struct ForwardPlan {
  enum Slot { kResidual, kNormalized, kQkv, kQuery, kAttention, kOutput, kGateUp,
              kActivated, kGathered, kWorkspace, kCount };
  std::array<Shape, kCount> shapes;
  size_t total_bytes = 0;
  static Result<ForwardPlan> create(const ModelConfig& cfg, const Backend& backend,
                                    int32_t tokens, int32_t logits, int32_t max_seq_len);
  Result<std::array<TensorView, kCount>> allocate(Arena& arena) const;
};

}  // namespace ignis::detail
