#include "backend/cpu_ref/qwen4/qwen4_ops_cpu.h"

#include "backend/cpu_ref/qwen4/common.h"

namespace ignis::detail {

Status CpuRefQwen4Ops::causal_conv_silu(const TensorView& x, const TensorView& w, int32_t dilation,
    const AttentionMetadata& meta, const TensorView& slots, const TensorView& state,
    const TensorView& out) {
  if (!cpu_rows(x, DType::kF32) || !weight_dense(w, 3) || !cpu_dense(state, DType::kF32, 3) ||
      dilation <= 0 || w.dim(2) <= 0 || w.dim(2) - 1 > INT64_MAX / dilation) {
    return invalid_argument("invalid causal convolution layouts");
  }
  const auto channels = x.dim(1), taps = w.dim(2), depth = (taps - 1) * dilation;
  if (w.dim(0) != channels || w.dim(1) != 1 || state.dim(1) != depth || state.dim(2) != channels ||
      !f32_matrix(out, x.dim(0), channels) || !disjoint(out, {&state, &x, &w, &slots}) ||
      !disjoint(state, {&x, &w, &slots}) || !batch_disjoint(state, meta) || !batch_disjoint(out, meta)) {
    return invalid_argument("invalid causal convolution shapes or aliasing");
  }
  IGNIS_RETURN_IF_ERROR(validate_sequence_state(meta, slots, x.dim(0), state.dim(0)));
  const auto* starts = meta.query_start_loc.data_as<int32_t>();
  const auto* lens = meta.seq_lens.data_as<int32_t>();
  const auto* slot_ids = slots.data_as<int32_t>();
  return pool_.parallel_for(channels, [&](int64_t first, int64_t last) {
    for (int64_t b = 0; b < meta.num_seqs; ++b) {
      auto* ring = state.data_as<float>();
      if (depth) ring += slot_ids[b] * state.stride(0);
      int64_t pos = lens[b] - (starts[b + 1] - starts[b]);
      for (auto t = starts[b]; t < starts[b + 1]; ++t, ++pos) {
        const auto* row = x.data_as<float>() + t * x.stride(0);
        auto* dst = out.data_as<float>() + t * out.stride(0);
        for (auto c = first; c < last; ++c) {
          dst[c] = conv_channel(ring, pos, depth, channels, c, row[c], w, taps, dilation);
          if (depth) ring[pos % depth * channels + c] = row[c];
        }
      }
    }
  });
}

}  // namespace ignis::detail
