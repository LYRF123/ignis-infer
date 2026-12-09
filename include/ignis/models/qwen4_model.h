#pragma once

#include "ignis/backend/backend.h"
#include "ignis/models/qwen4_state.h"
#include "ignis/models/weight_store.h"

namespace ignis {

// Host-side observation of transient CPU tensors for differential tests. A
// callback must copy any values it needs before returning.
struct Qwen4Trace {
  enum class Kind { kStreams, kRouter, kSelection };
  void* context = nullptr;
  void (*observe)(void*, Kind, int32_t layer, const TensorView&, const TensorView&) = nullptr;
};

class Qwen4Model final : public CausalLM {
 public:
  static Result<std::unique_ptr<Qwen4Model>> load(const Qwen4Config& cfg,
      std::shared_ptr<const WeightStore> store, Backend& backend, const RuntimeLimits& limits,
      std::vector<int32_t> generation_eos = {}, Allocator& alloc = CpuAllocator::global());
  static Result<std::unique_ptr<Qwen4Model>> load_from_dir(const std::filesystem::path& dir,
      Backend& backend, const RuntimeLimits& limits);
  ~Qwen4Model() override;
  const Qwen4Config& qwen4_config() const noexcept;
  const ModelConfig& config() const noexcept override;
  const RuntimeLimits& limits() const noexcept override;
  size_t arena_bytes() const noexcept override;
  KvCacheConfig kv_cache_config(int32_t blocks, int32_t block_size) const noexcept override;
  int32_t kv_block_multiple() const noexcept override;
  Result<std::unique_ptr<SequenceStateStore>> create_state_store(int32_t slots, Allocator& alloc) const override;
  Status forward(const ForwardBatch&, PagedKvCache&, Arena&, const TensorView& logits) override;
  Status forward_with_trace(const ForwardBatch&, PagedKvCache&, Arena&, const TensorView& logits,
                            const Qwen4Trace& trace);

 private:
  struct Impl;
  explicit Qwen4Model(std::unique_ptr<Impl> impl) noexcept;
  Status prefill_kv(const ForwardBatch&, PagedKvCache&, Arena&, const TensorView&) override;
  Status forward_impl(const ForwardBatch&, PagedKvCache&, Arena&, const TensorView&, const Qwen4Trace&);
  std::unique_ptr<Impl> impl_;
};

}  // namespace ignis
