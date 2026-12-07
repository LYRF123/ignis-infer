#include "models/llama_family/forward_plan.h"

namespace ignis::detail {

Result<ForwardPlan> ForwardPlan::create(const ModelConfig& cfg, const Backend& backend,
                                        int32_t tokens, int32_t logits, int32_t max_seq_len) {
  ForwardPlan plan;
  // Each buffer is aligned, including the first one at an arbitrary entry mark.
  plan.total_bytes = kDefaultAlignment - 1;
  const int64_t h = cfg.hidden_size;
  const int64_t q = cfg.q_size();
  const int64_t i = cfg.intermediate_size;
  const size_t workspace = backend.attention_workspace_bytes(
      max_seq_len, static_cast<int32_t>(cfg.num_attention_heads));
  if (workspace > INT64_MAX) return resource_exhausted("attention workspace too large");
  const int64_t rows[][3] = {
    {tokens, h}, {tokens, h}, {tokens, q + 2 * cfg.kv_size()},
    {tokens, cfg.num_attention_heads, cfg.head_dim}, {tokens, q}, {tokens, h},
    {tokens, 2 * i}, {tokens, i}, {logits, h}, {static_cast<int64_t>(workspace)}
  };
  for (size_t slot = 0; slot < kCount; ++slot) {
    const size_t rank = slot == kQuery ? 3 : (slot == kWorkspace ? 1 : 2);
    IGNIS_ASSIGN_OR_RETURN(auto shape, Shape::from_dims({rows[slot], rank}));
    plan.shapes[slot] = shape;
    const auto item = slot == kWorkspace ? sizeof(uint8_t) : sizeof(float);
    const auto elements = static_cast<size_t>(shape.numel());
    if (elements > (SIZE_MAX - (kDefaultAlignment - 1)) / item) {
      return resource_exhausted("forward buffer size overflow");
    }
    const auto aligned = (elements * item + kDefaultAlignment - 1) & ~(kDefaultAlignment - 1);
    if (__builtin_add_overflow(plan.total_bytes, aligned, &plan.total_bytes)) {
      return resource_exhausted("forward arena size overflow");
    }
  }
  return plan;
}

Result<std::array<TensorView, ForwardPlan::kCount>> ForwardPlan::allocate(Arena& arena) const {
  std::array<TensorView, kCount> views{};
  for (size_t slot = 0; slot < kCount; ++slot) {
    IGNIS_ASSIGN_OR_RETURN(views[slot], arena.allocate_tensor(
        slot == kWorkspace ? DType::kU8 : DType::kF32, shapes[slot]));
  }
  return views;
}

}  // namespace ignis::detail
