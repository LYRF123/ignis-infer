#include "ignis/backend/cpu_ref_backend.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "backend/cpu_ref/validate.h"

namespace ignis {

size_t CpuRefBackend::attention_workspace_bytes(int32_t max_seq_len, int32_t) const noexcept {
  return max_seq_len > 0 ? static_cast<size_t>(max_seq_len) * sizeof(double) : 0;
}

Status CpuRefBackend::attention(const TensorView& q, const TensorView& k, const TensorView& v,
                                const AttentionMetadata& meta, float scale,
                                const TensorView& workspace, const TensorView& out) {
  using namespace detail;
  if (!cpu_dense(q, DType::kF32, 3) || !cpu_dense(out, DType::kF32, 3) ||
      q.shape() != out.shape() || !cache_pair(k, v) || q.dim(1) <= 0 ||
      q.dim(1) % k.dim(2) || q.dim(2) != k.dim(3) || !std::isfinite(scale) || scale <= 0) {
    return invalid_argument("attention layouts or scale");
  }
  IGNIS_RETURN_IF_ERROR(validate_attention_metadata(meta, q.dim(0), k.dim(0), k.dim(1)));
  if (!meta.kv_slot_state.empty()) {
    if (meta.kv_slot_state.size() != static_cast<size_t>(k.dim(0) * k.dim(1))) {
      return invalid_argument("invalid KV slot state size");
    }
    IGNIS_RETURN_IF_ERROR(validate_kv_access(meta, k.dim(1), meta.kv_slot_state, false));
  }
  const size_t bytes = attention_workspace_bytes(meta.max_seq_len, 0);
  if (!workspace_valid(workspace, bytes, alignof(double)) ||
      !disjoint(out, {&q, &k, &v, &workspace, &meta.query_start_loc, &meta.seq_lens,
                       &meta.block_tables, &meta.slot_mapping, &meta.positions}) ||
      !disjoint(workspace, {&q, &k, &v, &meta.query_start_loc, &meta.seq_lens,
                            &meta.block_tables, &meta.slot_mapping, &meta.positions})) {
    return invalid_argument("attention workspace or aliasing");
  }
  const auto* starts = meta.query_start_loc.data_as<int32_t>();
  const auto* table = meta.block_tables.data_as<int32_t>();
  const auto* position = meta.positions.data_as<int32_t>();
  const auto* queries = q.data_as<float>();
  const auto* keys = k.data_as<float>();
  const auto* values = v.data_as<float>();
  auto* dest = out.data_as<float>();
  auto* scores = static_cast<double*>(workspace.data());
  const auto hq = q.dim(1);
  const auto hkv = k.dim(2);
  const auto width = q.dim(2);
  const auto bs = k.dim(1);
  for (int32_t seq = 0; seq < meta.num_seqs; ++seq) {
    if (starts[seq] == starts[seq + 1]) continue;
    const auto* pages = table + seq * meta.block_tables.stride(0);
    for (int64_t t = starts[seq]; t < starts[seq + 1]; ++t) {
      const int64_t length = int64_t{position[t]} + 1;
      for (int64_t h = 0; h < hq; ++h) {
        const auto* query = queries + (t * hq + h) * width;
        const auto kv_head = h / (hq / hkv);
        const auto kv_offset = [&](int64_t p) {
          return ((pages[p / bs] * bs + p % bs) * hkv + kv_head) * width;
        };
        double maximum = -std::numeric_limits<double>::infinity();
        for (int64_t p = 0; p < length; ++p) {
          const auto* key = keys + kv_offset(p);
          double dot = 0;
          for (int64_t i = 0; i < width; ++i) dot += double(query[i]) * key[i];
          scores[p] = dot * scale;
          maximum = std::max(maximum, scores[p]);
        }
        double total = 0;
        for (int64_t p = 0; p < length; ++p) {
          scores[p] = std::exp(scores[p] - maximum);
          total += scores[p];
        }
        for (int64_t i = 0; i < width; ++i) {
          double sum = 0;
          for (int64_t p = 0; p < length; ++p) sum += scores[p] * values[kv_offset(p) + i];
          dest[(t * hq + h) * width + i] = static_cast<float>(sum / total);
        }
      }
    }
  }
  return {};
}

}  // namespace ignis
