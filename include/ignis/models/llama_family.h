#pragma once

#include "ignis/backend/backend.h"
#include "ignis/models/causal_lm.h"
#include "ignis/models/weight_store.h"

namespace ignis {

class LlamaFamilyModel final : public CausalLM {
 public:
  static Result<std::unique_ptr<LlamaFamilyModel>> load(
      const ModelConfig& cfg, std::shared_ptr<const WeightStore> weights, Backend& backend,
      const RuntimeLimits& limits, Allocator& alloc = CpuAllocator::global());
  static Result<std::unique_ptr<LlamaFamilyModel>> load_from_dir(
      const std::filesystem::path& dir, Backend& backend, const RuntimeLimits& limits);
  KvCacheConfig kv_cache_config(int32_t num_blocks, int32_t block_size) const noexcept override;
  ~LlamaFamilyModel() override;
  const ModelConfig& config() const noexcept override;
  const RuntimeLimits& limits() const noexcept override;
  size_t arena_bytes() const noexcept override;
  Status forward(const ForwardBatch& batch, PagedKvCache& kv, Arena& arena,
                 const TensorView& logits_out) override;
 private:
  Status prefill_kv(const ForwardBatch& batch, PagedKvCache& kv, Arena& arena,
                    const TensorView& fallback_logits) override;
  Status forward_impl(const ForwardBatch& batch, PagedKvCache& kv, Arena& arena,
                      const TensorView& logits);
  struct Impl;
  explicit LlamaFamilyModel(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ignis
