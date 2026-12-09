#pragma once

#include <array>

#include "ignis/models/causal_lm.h"
#include "ignis/models/qwen4_config.h"

namespace ignis {

class Qwen4StateStore final : public SequenceStateStore {
 public:
  static Result<std::unique_ptr<Qwen4StateStore>> create(const Qwen4TextConfig& config,
      int32_t num_slots, const void* owner, Allocator& alloc);

  int32_t num_slots() const noexcept override;
  size_t bytes() const noexcept override;
  Result<int32_t> acquire() override;
  Status release(int32_t slot) override;
  Status reset(int32_t slot) override;
  int64_t tokens(int32_t slot) const noexcept override;
  bool poisoned(int32_t slot) const noexcept override;
  const void* owner() const noexcept override;

  TensorView delta_S(int32_t ordinal) const;
  TensorView delta_conv(int32_t ordinal) const;
  TensorView ple_ctx(int32_t ordinal) const;
  TensorView ple_conv(int32_t ordinal) const;
  TensorView index_tail(int32_t ordinal) const;

 private:
  friend class Qwen4Model;
  enum Category { kDelta, kDeltaConv, kPleConv, kIndex, kPleCtx, kCategories };
  struct Region {
    Shape shape;
    size_t offset = 0;
    int32_t layers = 0;
    DType dtype = DType::kF32;
  };
  TensorView view(Category category, int32_t ordinal) const;
  void initialize(int32_t slot, bool poison);
  bool acquired(int32_t slot) const noexcept;
  bool matches(const Qwen4TextConfig& cfg) const noexcept;

  Buffer storage_;
  std::array<Region, kCategories> regions_;
  std::vector<int64_t> tokens_;
  std::vector<uint8_t> poisoned_;
  std::vector<int32_t> free_;
  const void* owner_ = nullptr;
  int32_t eos_ = 0;
};

}  // namespace ignis
