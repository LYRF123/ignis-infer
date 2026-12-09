#include "models/qwen4/forward_plan.h"

#include <algorithm>

namespace ignis::detail {
namespace {

constexpr auto kAlignment = alignof(double);

bool align_bytes(size_t& bytes) {
  const auto pad = (size_t{0} - bytes) & (kAlignment - 1);
  return !__builtin_add_overflow(bytes, pad, &bytes);
}

Result<size_t> region_bytes(int32_t rows, std::initializer_list<int64_t> widths, size_t tail = 0) {
  size_t bytes = 0;
  for (const auto width : widths) {
    if (width < 0 || uint64_t(width) > SIZE_MAX / sizeof(float) / std::max(rows, 1) ||
        !align_bytes(bytes) ||
        __builtin_add_overflow(bytes, static_cast<size_t>(width) * rows * sizeof(float), &bytes)) {
      return resource_exhausted("Qwen4 forward scratch size overflow");
    }
  }
  if (!align_bytes(bytes) || __builtin_add_overflow(bytes, tail, &bytes) || !align_bytes(bytes)) {
    return resource_exhausted("Qwen4 forward scratch size overflow");
  }
  return bytes;
}

}  // namespace

Result<Qwen4ForwardPlan> Qwen4ForwardPlan::create(const Qwen4TextConfig& c, const Qwen4Ops& ops,
    int32_t tokens, int32_t logits, int32_t max_seq_len) {
  const auto h = c.hidden_size, width = c.hc_hidden_size();
  const auto hq = c.num_attention_heads * c.head_dim, kv = c.num_key_value_heads * c.head_dim;
  const auto vl = c.linear_value_dim(), cv = c.linear_conv_dim(), hv = c.linear_num_value_heads;
  const auto index_q = c.indexer_n_heads * c.indexer_head_dim;
  const auto selected = c.indexer_budget + c.indexer_compress_ratio - 1;
  if (width > INT64_MAX / 3 || hq > INT64_MAX / 2 ||
      index_q > INT64_MAX - c.indexer_head_dim || tokens <= 0 || logits < 0 || logits > tokens) {
    return invalid_argument("invalid Qwen4 forward plan dimensions");
  }
  Qwen4ForwardPlan plan;
  IGNIS_ASSIGN_OR_RETURN(plan.persistent_bytes,
      region_bytes(tokens, {width, h, h, c.hc_count, 2 * width + c.hc_lowrank}));
  IGNIS_ASSIGN_OR_RETURN(const auto delta, region_bytes(tokens, {cv, cv, vl, hv, hv, vl, vl}));
  IGNIS_ASSIGN_OR_RETURN(const auto qsa, region_bytes(tokens, {2 * hq, kv, kv, hq,
      index_q + c.indexer_head_dim, index_q, selected, 1, hq},
      ops.workspace_bytes(tokens, max_seq_len)));
  IGNIS_ASSIGN_OR_RETURN(const auto ple, region_bytes(tokens, {2 * c.ngram_heads(),
      c.ple_embed_dim, width, h, 3 * width}));
  IGNIS_ASSIGN_OR_RETURN(const auto moe, region_bytes(tokens, {c.num_experts, c.num_experts_per_tok,
      c.num_experts_per_tok, 2 * c.shared_expert_intermediate_size, c.shared_expert_intermediate_size,
      h, 1}, ops.moe_workspace_bytes(tokens, h, c.moe_intermediate_size, c.num_experts,
                                      c.num_experts_per_tok)));
  IGNIS_ASSIGN_OR_RETURN(const auto gather, region_bytes(logits, {width, h}));
  plan.temporary_bytes = std::max({delta, qsa, ple, moe, gather});
  if (__builtin_add_overflow(plan.persistent_bytes, plan.temporary_bytes, &plan.total_bytes) ||
      __builtin_add_overflow(plan.total_bytes, kAlignment - 1, &plan.total_bytes) ||
      plan.total_bytes > INT64_MAX) {
    return resource_exhausted("Qwen4 forward arena size overflow");
  }
  return plan;
}

Result<void*> Qwen4ForwardPlan::allocate(Arena& arena) const {
  // Reserve the full footprint so the high-water mark includes worst-case
  // entry padding even when the caller's mark is already aligned.
  IGNIS_ASSIGN_OR_RETURN(auto base, arena.allocate(total_bytes, 1));
  const auto address = reinterpret_cast<uintptr_t>(base);
  return static_cast<std::byte*>(base) + ((uintptr_t{0} - address) & (kAlignment - 1));
}

TensorView Qwen4Scratch::tensor(Shape shape, DType dtype) {
  IGNIS_CHECK(align_bytes(used_));
  const auto item = dtype_size(dtype);
  IGNIS_CHECK(used_ <= capacity_ && static_cast<uint64_t>(shape.numel()) <= (capacity_ - used_) / item);
  const auto view = TensorView::make(base_ + used_, dtype, shape).value();
  used_ += view.nbytes();
  return view;
}

}  // namespace ignis::detail
