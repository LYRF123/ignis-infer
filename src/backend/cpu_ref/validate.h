#pragma once

#include <initializer_list>

#include "ignis/backend/attention_metadata.h"

namespace ignis::detail {

bool cpu_dense(const TensorView& view, DType dtype, int rank) noexcept;
bool cpu_rows(const TensorView& view, DType dtype) noexcept;
bool weight_dense(const TensorView& view, int rank) noexcept;
bool weight_rows(const TensorView& view) noexcept;
bool overlaps(const TensorView& a, const TensorView& b) noexcept;
bool disjoint(const TensorView& out, std::initializer_list<const TensorView*> inputs) noexcept;
bool workspace_valid(const TensorView& view, size_t bytes, size_t alignment) noexcept;
bool cache_pair(const TensorView& k, const TensorView& v) noexcept;
Status validate_attention_metadata(const AttentionMetadata& meta, int64_t tokens,
                                   int64_t blocks, int64_t block_size);

// Raw RoPE calls can omit sequence metadata. In that case only write slots can be checked.
Status validate_raw_kv_writes(const AttentionMetadata& meta, int64_t blocks, int64_t block_size);

inline constexpr uint8_t kKvValid = 1;
inline constexpr uint8_t kKvPending = 2;

// Call after validating attention metadata and setting pending bits for unique write slots.
Status validate_kv_access(const AttentionMetadata& meta, int64_t block_size,
                          std::span<const uint8_t> slot_state, bool check_writes);

}  // namespace ignis::detail
