#include "ignis/models/qwen4_state.h"

#include <algorithm>
#include <limits>
#include <new>

namespace ignis {

Result<std::unique_ptr<Qwen4StateStore>> Qwen4StateStore::create(const Qwen4TextConfig& c,
    int32_t slots, const void* owner, Allocator& alloc) try {
  IGNIS_RETURN_IF_ERROR(c.validate());
  if (slots <= 0 || !owner) return invalid_argument("invalid Qwen4 state slots or owner");
  if (alloc.device() != Device::cpu()) return unimplemented("Qwen4 state requires CPU allocation");
  auto store = std::make_unique<Qwen4StateStore>();
  store->owner_ = owner;
  store->eos_ = c.eos_token_id;
  const auto linear = c.count(Qwen4LayerKind::kLinearAttention);
  const auto indexed = c.count(Qwen4LayerKind::kIndexedAttention);
  const auto ple = static_cast<int32_t>(c.ple_layer_ids.size());
  const auto region = [&](Category type, DType dtype, int32_t layers, std::initializer_list<int64_t> dims) {
    auto shape = Shape::from_dims(dims);
    if (!shape.ok()) return shape.status();
    store->regions_[type] = {*shape, 0, layers, dtype};
    return Status{};
  };
  IGNIS_RETURN_IF_ERROR(region(kDelta, DType::kF32, linear,
                              {slots, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim}));
  IGNIS_RETURN_IF_ERROR(region(kDeltaConv, DType::kF32, linear,
                              {slots, c.linear_conv_kernel_dim - 1, c.linear_conv_dim()}));
  IGNIS_RETURN_IF_ERROR(region(kPleConv, DType::kF32, ple,
                              {slots, c.ple_conv_state_len(), c.hc_hidden_size()}));
  IGNIS_RETURN_IF_ERROR(region(kIndex, DType::kF32, indexed,
                              {slots, c.indexer_compress_ratio, c.indexer_head_dim}));
  IGNIS_RETURN_IF_ERROR(region(kPleCtx, DType::kI32, ple, {slots, c.ngram_size - 1}));
  size_t bytes = 0;
  for (auto& r : store->regions_) {
    r.offset = bytes;
    if (!r.layers) continue;
    const size_t item = dtype_size(r.dtype);
    if (static_cast<uint64_t>(r.shape.numel()) > (static_cast<size_t>(INT64_MAX) - bytes) / item / r.layers) {
      return resource_exhausted("Qwen4 state size overflow");
    }
    bytes += static_cast<size_t>(r.shape.numel()) * item * r.layers;
  }
  IGNIS_ASSIGN_OR_RETURN(store->storage_, Buffer::allocate(alloc, bytes));
  store->tokens_.resize(slots, -1);
  store->poisoned_.resize(slots);
  store->free_.reserve(slots);
  for (int32_t slot = slots; slot > 0; --slot) {
    store->free_.push_back(slot - 1);
    store->initialize(slot - 1, false);
  }
  return store;
} catch (const std::bad_alloc&) {
  return resource_exhausted("cannot allocate Qwen4 state");
}

int32_t Qwen4StateStore::num_slots() const noexcept { return static_cast<int32_t>(tokens_.size()); }
size_t Qwen4StateStore::bytes() const noexcept { return storage_.size(); }
const void* Qwen4StateStore::owner() const noexcept { return owner_; }
bool Qwen4StateStore::acquired(int32_t slot) const noexcept { return tokens(slot) >= 0; }
int64_t Qwen4StateStore::tokens(int32_t slot) const noexcept {
  return slot >= 0 && slot < num_slots() ? tokens_[slot] : -1;
}
bool Qwen4StateStore::poisoned(int32_t slot) const noexcept {
  return slot >= 0 && slot < num_slots() && poisoned_[slot];
}

bool Qwen4StateStore::matches(const Qwen4TextConfig& c) const noexcept {
  const auto slots = num_slots();
  const auto linear = c.count(Qwen4LayerKind::kLinearAttention);
  const auto indexed = c.count(Qwen4LayerKind::kIndexedAttention);
  const auto ple = static_cast<int32_t>(c.ple_layer_ids.size());
  const auto match = [&](Category category, int32_t layers, std::initializer_list<int64_t> dims) {
    const auto& region = regions_[category];
    const auto stored = region.shape.dims();
    return region.layers == layers && std::equal(stored.begin(), stored.end(), dims.begin(), dims.end());
  };
  return eos_ == c.eos_token_id &&
         match(kDelta, linear, {slots, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim}) &&
         match(kDeltaConv, linear, {slots, c.linear_conv_kernel_dim - 1, c.linear_conv_dim()}) &&
         match(kPleConv, ple, {slots, c.ple_conv_state_len(), c.hc_hidden_size()}) &&
         match(kIndex, indexed, {slots, c.indexer_compress_ratio, c.indexer_head_dim}) &&
         match(kPleCtx, ple, {slots, c.ngram_size - 1});
}

Result<int32_t> Qwen4StateStore::acquire() {
  if (free_.empty()) return resource_exhausted("no Qwen4 state slots available");
  const auto slot = free_.back();
  free_.pop_back();
  initialize(slot, false);
  tokens_[slot] = 0;
  poisoned_[slot] = 0;
  return slot;
}

Status Qwen4StateStore::release(int32_t slot) {
  if (!acquired(slot)) return invalid_argument("invalid or already released Qwen4 state slot");
  tokens_[slot] = -1;
  poisoned_[slot] = 0;
#if defined(IGNIS_DEBUG_POISON)
  initialize(slot, true);
  poisoned_[slot] = 1;
#endif
  free_.push_back(slot);
  return {};
}

Status Qwen4StateStore::reset(int32_t slot) {
  if (!acquired(slot)) return invalid_argument("Qwen4 state slot is not acquired");
  initialize(slot, false);
  tokens_[slot] = 0;
  poisoned_[slot] = 0;
  return {};
}

TensorView Qwen4StateStore::view(Category category, int32_t ordinal) const {
  const auto& r = regions_[category];
  IGNIS_CHECK(ordinal >= 0 && ordinal < r.layers);
  const auto bytes = static_cast<size_t>(r.shape.numel()) * dtype_size(r.dtype);
  return storage_.view(r.dtype, r.shape, r.offset + static_cast<size_t>(ordinal) * bytes).value();
}
TensorView Qwen4StateStore::delta_S(int32_t ordinal) const { return view(kDelta, ordinal); }
TensorView Qwen4StateStore::delta_conv(int32_t ordinal) const { return view(kDeltaConv, ordinal); }
TensorView Qwen4StateStore::ple_ctx(int32_t ordinal) const { return view(kPleCtx, ordinal); }
TensorView Qwen4StateStore::ple_conv(int32_t ordinal) const { return view(kPleConv, ordinal); }
TensorView Qwen4StateStore::index_tail(int32_t ordinal) const { return view(kIndex, ordinal); }

void Qwen4StateStore::initialize(int32_t slot, bool poison) {
  for (int category = 0; category < kCategories; ++category) {
    for (int32_t layer = 0; layer < regions_[category].layers; ++layer) {
      const auto row = view(static_cast<Category>(category), layer).select(0, slot).value();
      if (category == kPleCtx) {
        std::fill_n(row.data_as<int32_t>(), row.numel(), poison ? -1 : eos_);
      } else {
        std::fill_n(row.data_as<float>(), row.numel(), poison ? std::numeric_limits<float>::quiet_NaN() : 0.f);
      }
    }
  }
}

}  // namespace ignis
