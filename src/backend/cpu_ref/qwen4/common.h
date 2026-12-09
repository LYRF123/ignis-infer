#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>

#include "backend/cpu_ref/validate.h"

namespace ignis::detail {

inline double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double silu(double x) { return x * sigmoid(x); }

inline float read_weight(const TensorView& weight, int64_t i) {
  if (weight.dtype() == DType::kF32) return weight.data_as<float>()[i];
  if (weight.dtype() == DType::kBF16) return bf16_bits_to_f32(weight.data_as<bf16_t>()[i].bits);
  return f16_bits_to_f32(weight.data_as<f16_t>()[i].bits);
}

inline double square_sum(const float* x, int64_t width) {
  double sum = 0;
  for (int64_t i = 0; i < width; ++i) sum += double(x[i]) * x[i];
  return sum;
}

inline void rmsnorm1p(const float* x, const TensorView& w, int64_t width, float eps, float* out, int64_t offset = 0) {
  const auto inv = 1.0 / std::sqrt(square_sum(x, width) / width + eps);
  for (int64_t i = 0; i < width; ++i) {
    const float normalized = static_cast<float>(double(x[i]) * inv);
    out[i] = static_cast<float>(double(normalized) * (1.0 + read_weight(w, offset + i)));
  }
}

inline bool f32_matrix(const TensorView& x, int64_t rows, int64_t cols) {
  return cpu_rows(x, DType::kF32) && x.dim(0) == rows && x.dim(1) == cols && cols > 0;
}
inline bool weight_vector(const TensorView& w, int64_t width) {
  return weight_dense(w, 1) && w.dim(0) == width && width > 0;
}
inline bool valid_eps(float eps) { return eps > 0 && std::isfinite(eps); }

inline bool batch_disjoint(const TensorView& out, const AttentionMetadata& meta) {
  return disjoint(out, {&meta.query_start_loc, &meta.seq_lens, &meta.block_tables,
                        &meta.slot_mapping, &meta.positions});
}

Status validate_sequence_state(const AttentionMetadata& meta, const TensorView& slots,
                               int64_t tokens, int64_t state_slots);

inline int64_t token_sequence(const AttentionMetadata& meta, int64_t token) {
  const auto* starts = meta.query_start_loc.data_as<int32_t>();
  return std::upper_bound(starts, starts + meta.num_seqs + 1, token) - starts - 1;
}

inline int64_t physical_slot(const AttentionMetadata& meta, int64_t seq, int64_t pos, int64_t bs) {
  return int64_t{meta.block_tables.data_as<int32_t>()[seq * meta.block_tables.stride(0) + pos / bs]}
         * bs + pos % bs;
}

// The oldest kernel tap has the largest lag. The caller writes the current
// input into the ring only after all needed values at this position are read.
inline float conv_channel(const float* ring, int64_t pos, int64_t depth, int64_t width,
                          int64_t channel, float current, const TensorView& w,
                          int64_t taps, int64_t dilation) {
  double sum = 0;
  for (int64_t tap = 0; tap < taps; ++tap) {
    const int64_t history = pos - (taps - 1 - tap) * dilation;
    if (history >= 0) {
      const float x = history == pos ? current : ring[(history % depth) * width + channel];
      sum += double(x) * read_weight(w, channel * taps + tap);
    }
  }
  return static_cast<float>(silu(sum));
}

}  // namespace ignis::detail
