#include "backend/cpu_ref/validate.h"

#include <algorithm>

namespace ignis::detail {
namespace {

bool weight_dtype(DType dtype) noexcept {
  return dtype == DType::kF32 || dtype == DType::kBF16 || dtype == DType::kF16;
}

uintptr_t extent(const TensorView& view) noexcept {
  size_t last = 0;
  for (int i = 0; i < view.rank(); ++i) {
    last += static_cast<size_t>(view.dim(i) - 1) * view.stride(i);
  }
  return (last + 1) * dtype_size(view.dtype());
}

}  // namespace

bool cpu_dense(const TensorView& view, DType dtype, int rank) noexcept {
  return view.defined() && view.device() == Device::cpu() && view.dtype() == dtype &&
         view.rank() == rank && view.is_contiguous();
}
bool cpu_rows(const TensorView& view, DType dtype) noexcept {
  return view.defined() && view.device() == Device::cpu() && view.dtype() == dtype &&
         view.rank() == 2 && view.stride(1) == 1 && view.stride(0) >= view.dim(1);
}
bool weight_dense(const TensorView& view, int rank) noexcept {
  return weight_dtype(view.dtype()) && cpu_dense(view, view.dtype(), rank);
}
bool weight_rows(const TensorView& view) noexcept {
  return weight_dtype(view.dtype()) && cpu_rows(view, view.dtype());
}
bool overlaps(const TensorView& a, const TensorView& b) noexcept {
  if (!a.numel() || !b.numel() || a.device() != b.device()) return false;
  const auto begin_a = reinterpret_cast<uintptr_t>(a.data());
  const auto begin_b = reinterpret_cast<uintptr_t>(b.data());
  return begin_a < begin_b + extent(b) && begin_b < begin_a + extent(a);
}
bool disjoint(const TensorView& out, std::initializer_list<const TensorView*> inputs) noexcept {
  for (const auto* in : inputs) {
    if (overlaps(out, *in)) return false;
  }
  return true;
}
bool workspace_valid(const TensorView& view, size_t bytes, size_t alignment) noexcept {
  if (!bytes && !view.defined()) return true;
  return view.defined() && view.rank() == 1 && view.device() == Device::cpu() &&
         view.is_contiguous() && view.nbytes() >= bytes &&
         reinterpret_cast<uintptr_t>(view.data()) % alignment == 0;
}
bool cache_pair(const TensorView& k, const TensorView& v) noexcept {
  return cpu_dense(k, DType::kF32, 4) && cpu_dense(v, DType::kF32, 4) &&
         k.shape() == v.shape() && k.numel() > 0 && !overlaps(k, v);
}

Status validate_attention_metadata(const AttentionMetadata& meta, int64_t tokens,
                                   int64_t blocks, int64_t block_size) {
  const int64_t sequences = meta.num_seqs;
  if (sequences < 0 || tokens != meta.num_tokens || tokens < 0 || blocks <= 0 || block_size <= 0 ||
      !cpu_dense(meta.query_start_loc, DType::kI32, 1) ||
      !cpu_dense(meta.seq_lens, DType::kI32, 1) ||
      !cpu_rows(meta.block_tables, DType::kI32) ||
      !cpu_dense(meta.slot_mapping, DType::kI32, 1) ||
      !cpu_dense(meta.positions, DType::kI32, 1) ||
      meta.query_start_loc.dim(0) != sequences + 1 || meta.seq_lens.dim(0) != sequences ||
      meta.block_tables.dim(0) != sequences || meta.slot_mapping.dim(0) != tokens ||
      meta.positions.dim(0) != tokens) {
    return invalid_argument("invalid attention metadata shapes");
  }
  const auto* starts = meta.query_start_loc.data_as<int32_t>();
  const auto* lengths = meta.seq_lens.data_as<int32_t>();
  const auto* tables = meta.block_tables.data_as<int32_t>();
  const auto* positions = meta.positions.data_as<int32_t>();
  const auto* slots = meta.slot_mapping.data_as<int32_t>();
  if (starts[0] != 0 || starts[sequences] != tokens) {
    return invalid_argument("invalid query_start_loc endpoints");
  }
  int64_t max_seq_len = 0;
  int64_t max_query_len = 0;
  for (int64_t seq = 0; seq < sequences; ++seq) {
    const int64_t begin = starts[seq];
    const int64_t end = starts[seq + 1];
    const int64_t len = lengths[seq];
    if (begin > end || end > tokens || len < end - begin) {
      return invalid_argument("invalid sequence or query length");
    }
    const int64_t needed = (len + block_size - 1) / block_size;
    if (needed > meta.block_tables.dim(1)) return invalid_argument("short KV block table");
    if (!needed) continue;
    const int64_t row = seq * meta.block_tables.stride(0);
    for (int64_t i = 0; i < needed; ++i) {
      if (tables[row + i] < 0 || tables[row + i] >= blocks) {
        return invalid_argument("KV block out of range");
      }
    }
    for (int64_t t = begin; t < end; ++t) {
      const int64_t pos = len - (end - t);
      if (positions[t] != pos || (slots[t] != -1 &&
          slots[t] != tables[row + pos / block_size] * block_size + pos % block_size)) {
        return invalid_argument("position or slot does not match its block table");
      }
    }
    max_seq_len = std::max(max_seq_len, len);
    max_query_len = std::max(max_query_len, end - begin);
  }
  if (meta.max_seq_len != max_seq_len || meta.max_query_len != max_query_len) {
    return invalid_argument("invalid attention metadata maxima");
  }
  return {};
}

Status validate_raw_kv_writes(const AttentionMetadata& meta, int64_t blocks, int64_t block_size) {
  const auto* slots = meta.slot_mapping.data_as<int32_t>();
  if (!meta.query_start_loc.defined()) {
    for (int64_t t = 0; t < meta.num_tokens; ++t) {
      if (slots[t] >= 0 && std::find(slots, slots + t, slots[t]) != slots + t) {
        return invalid_argument("duplicate KV write slot");
      }
    }
    return {};
  }

  IGNIS_RETURN_IF_ERROR(validate_attention_metadata(meta, meta.num_tokens, blocks, block_size));
  const auto* starts = meta.query_start_loc.data_as<int32_t>();
  const auto* lengths = meta.seq_lens.data_as<int32_t>();
  const auto* tables = meta.block_tables.data_as<int32_t>();
  const auto* positions = meta.positions.data_as<int32_t>();
  for (int64_t seq = 0; seq < meta.num_seqs; ++seq) {
    if (!lengths[seq]) continue;
    const auto* pages = tables + seq * meta.block_tables.stride(0);
    for (int64_t page = 0, pos = 0; pos < lengths[seq]; ++page, pos += block_size) {
      const int64_t base = pages[page] * block_size;
      const int64_t count = std::min(block_size, lengths[seq] - pos);
      for (int64_t t = 0; t < meta.num_tokens; ++t) {
        const int64_t offset = slots[t] - base;
        if (offset >= 0 && offset < count &&
            (t < starts[seq] || t >= starts[seq + 1] || positions[t] != pos + offset)) {
          return invalid_argument("KV write aliases another logical position");
        }
      }
    }
  }
  return {};
}

Status validate_kv_access(const AttentionMetadata& meta, int64_t block_size,
                          std::span<const uint8_t> slot_state, bool check_writes) {
  const auto* starts = meta.query_start_loc.data_as<int32_t>();
  const auto* lengths = meta.seq_lens.data_as<int32_t>();
  const auto* tables = meta.block_tables.data_as<int32_t>();
  const auto* slots = meta.slot_mapping.data_as<int32_t>();
  for (int64_t seq = 0; seq < meta.num_seqs; ++seq) {
    const int64_t length = lengths[seq];
    const bool attended = starts[seq] != starts[seq + 1];
    if (!length || (!attended && !check_writes)) continue;
    const auto* pages = tables + seq * meta.block_tables.stride(0);
    const int64_t first_query = length - (starts[seq + 1] - starts[seq]);
    for (int64_t pos = 0; pos < length; ++pos) {
      const int64_t slot = pages[pos / block_size] * block_size + pos % block_size;
      const uint8_t state = slot_state[slot];
      if (check_writes && (state & kKvPending) &&
          (pos < first_query || slots[starts[seq] + (pos - first_query)] != slot)) {
        return invalid_argument("KV write aliases another logical position");
      }
      if (attended && !state) return invalid_argument("attention reads unwritten KV");
    }
  }
  return {};
}

}  // namespace ignis::detail
