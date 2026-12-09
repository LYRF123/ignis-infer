#include "backend/cpu_ref/qwen4/qwen4_ops_cpu.h"

#include "backend/cpu_ref/qwen4/common.h"

namespace ignis::detail {

size_t CpuRefQwen4Ops::workspace_bytes(int32_t, int32_t max_seq_len) const noexcept {
  if (max_seq_len <= 0) return 0;
  const auto workers = static_cast<size_t>(pool_.size());
  if (static_cast<size_t>(max_seq_len) > SIZE_MAX / sizeof(double) / workers) return SIZE_MAX;
  return sizeof(double) * workers * static_cast<size_t>(max_seq_len);
}

Status validate_sequence_state(const AttentionMetadata& meta, const TensorView& slots,
                               int64_t tokens, int64_t state_slots) {
  const int64_t sequences = meta.num_seqs;
  if (sequences < 0 || tokens < 0 || tokens != meta.num_tokens ||
      !cpu_dense(meta.query_start_loc, DType::kI32, 1) || meta.query_start_loc.dim(0) != sequences + 1 ||
      !cpu_dense(meta.seq_lens, DType::kI32, 1) || meta.seq_lens.dim(0) != sequences ||
      !cpu_dense(slots, DType::kI32, 1) || slots.dim(0) != sequences) {
    return invalid_argument("invalid sequence state metadata");
  }
  const auto* starts = meta.query_start_loc.data_as<int32_t>();
  const auto* lengths = meta.seq_lens.data_as<int32_t>();
  const auto* ids = slots.data_as<int32_t>();
  if (starts[0] != 0 || starts[sequences] != tokens) return invalid_argument("invalid sequence starts");
  for (int64_t b = 0; b < sequences; ++b) {
    if (starts[b] > starts[b + 1] || starts[b + 1] > tokens ||
        lengths[b] < starts[b + 1] - starts[b] || ids[b] < 0 || ids[b] >= state_slots ||
        std::find(ids, ids + b, ids[b]) != ids + b) {
      return invalid_argument("invalid sequence offset, length, or state slot");
    }
  }
  return {};
}

}  // namespace ignis::detail
