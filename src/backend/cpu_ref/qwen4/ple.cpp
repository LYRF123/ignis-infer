#include "backend/cpu_ref/qwen4/qwen4_ops_cpu.h"

#include "backend/cpu_ref/qwen4/common.h"

namespace ignis::detail {

Status CpuRefQwen4Ops::ple_embed(const TensorView& ids, const AttentionMetadata& meta,
    const TensorView& slots, const TensorView& ctx, int32_t eos, const TensorView& multipliers,
    const TensorView& sizes, const TensorView& offsets, const Fp8RowTableView& table,
    const TensorView& rows, const TensorView& emb) {
  if (!cpu_dense(ids, DType::kI32, 1) || !cpu_dense(ctx, DType::kI32, 2) || ctx.dim(1) != 2 ||
      !cpu_dense(multipliers, DType::kI64, 1) || multipliers.dim(0) != 3 ||
      !cpu_dense(sizes, DType::kI64, 1) || !cpu_dense(offsets, DType::kI64, 1) ||
      !cpu_rows(rows, DType::kI64) || !cpu_rows(emb, DType::kF32) || table.num_rows <= 0 ||
      table.rows_per_shard <= 0 || table.dim <= 0 || !(table.scale > 0) || !std::isfinite(table.scale) ||
      eos < 0) {
    return invalid_argument("invalid PLE embedding layout");
  }
  const auto heads = sizes.dim(0);
  if (heads <= 0 || heads % 2 || offsets.dim(0) != heads || rows.dim(1) != heads ||
      emb.dim(1) % heads || emb.dim(1) / heads != table.dim || rows.dim(0) != ids.dim(0) ||
      emb.dim(0) != ids.dim(0) || static_cast<uint64_t>((table.num_rows - 1) / table.rows_per_shard) >= table.shards.size() ||
      !disjoint(ctx, {&ids, &slots, &multipliers, &sizes, &offsets, &rows, &emb}) ||
      !disjoint(rows, {&ids, &slots, &multipliers, &sizes, &offsets, &emb}) ||
      !disjoint(emb, {&ids, &slots, &multipliers, &sizes, &offsets}) ||
      !batch_disjoint(rows, meta) || !batch_disjoint(emb, meta) || !batch_disjoint(ctx, meta)) {
    return invalid_argument("invalid PLE table shapes or aliasing");
  }
  for (const auto& shard : table.shards) {
    if (!cpu_dense(shard, DType::kF8E4M3, 2) || shard.dim(0) != table.rows_per_shard ||
        shard.dim(1) != table.dim || !disjoint(shard, {&rows, &emb, &ctx})) {
      return invalid_argument("invalid PLE shard");
    }
  }
  IGNIS_RETURN_IF_ERROR(validate_sequence_state(meta, slots, ids.dim(0), ctx.dim(0)));
  const auto* mod = sizes.data_as<int64_t>();
  const auto* base = offsets.data_as<int64_t>();
  const auto* mul = multipliers.data_as<int64_t>();
  for (int64_t h = 0; h < heads; ++h) {
    if (mod[h] <= 0 || base[h] < 0 || mod[h] > table.num_rows - base[h]) {
      return data_loss("PLE hash range exceeds table");
    }
  }
  if (mul[0] <= 0 || mul[1] <= 0 || mul[2] <= 0) return data_loss("invalid PLE multiplier");
  const auto* starts = meta.query_start_loc.data_as<int32_t>();
  const auto* lengths = meta.seq_lens.data_as<int32_t>();
  const auto* slot_ids = slots.data_as<int32_t>();
  const auto* input = ids.data_as<int32_t>();
  for (int64_t t = 0; t < ids.dim(0); ++t) {
    if (input[t] < 0) return out_of_range("negative PLE token id");
  }
  for (int64_t b = 0; b < meta.num_seqs; ++b) {
    auto* history = ctx.data_as<int32_t>() + 2 * slot_ids[b];
    int64_t pos = lengths[b] - (starts[b + 1] - starts[b]);
    for (auto t = starts[b]; t < starts[b + 1]; ++t, ++pos) {
      const auto t1 = pos >= 1 ? history[(pos - 1) % 2] : eos;
      const auto t2 = pos >= 2 && t1 != eos ? history[(pos - 2) % 2] : eos;
      const auto mix2 = (uint64_t(input[t]) * uint64_t(mul[0])) ^ (uint64_t(t1) * uint64_t(mul[1]));
      const auto mix3 = mix2 ^ (uint64_t(t2) * uint64_t(mul[2]));
      auto* output = emb.data_as<float>() + t * emb.stride(0);
      for (int64_t h = 0; h < heads; ++h) {
        const int64_t row = base[h] + static_cast<int64_t>((h < heads / 2 ? mix2 : mix3) % uint64_t(mod[h]));
        rows.data_as<int64_t>()[t * rows.stride(0) + h] = row;
        const auto* data = static_cast<const uint8_t*>(table.shards[row / table.rows_per_shard].data()) +
                           row % table.rows_per_shard * table.dim;
        for (int64_t i = 0; i < table.dim; ++i) {
          output[h * table.dim + i] = bf16_bits_to_f32(f32_to_bf16_bits(f8e4m3_bits_to_f32(data[i]) * table.scale));
        }
      }
      history[pos % 2] = input[t];
    }
  }
  return {};
}

Status CpuRefQwen4Ops::ple_gate_conv_add(const TensorView& key, const TensorView& val,
    const TensorView& norm_key, const TensorView& norm_query, const TensorView& norm_conv,
    const TensorView& conv, int32_t dilation, float eps, const AttentionMetadata& meta,
    const TensorView& slots, const TensorView& state, const TensorView& work, const TensorView& X) {
  if (!cpu_rows(X, DType::kF32) || !cpu_rows(val, DType::kF32) || val.dim(1) <= 0 ||
      !cpu_dense(state, DType::kF32, 3) || !weight_dense(conv, 3) || !valid_eps(eps) ||
      dilation <= 0 || conv.dim(2) < 2 || conv.dim(2) - 1 > INT64_MAX / dilation) {
    return invalid_argument("invalid PLE gate or convolution");
  }
  const auto t = X.dim(0), w = X.dim(1), h = val.dim(1), taps = conv.dim(2), depth = (taps - 1) * dilation;
  if (w <= 0 || w > INT64_MAX / 3 || w % h || !f32_matrix(key, t, w) || val.dim(0) != t ||
      !weight_vector(norm_key, w) || !weight_vector(norm_query, w) || !weight_vector(norm_conv, w) ||
      !f32_matrix(work, t, 3 * w) || state.dim(1) != depth || state.dim(2) != w ||
      conv.dim(0) != w || conv.dim(1) != 1 ||
      !disjoint(work, {&X, &key, &val, &norm_key, &norm_query, &norm_conv, &conv, &state, &slots}) ||
      !disjoint(X, {&key, &val, &norm_key, &norm_query, &norm_conv, &conv, &state, &slots}) ||
      !disjoint(state, {&key, &val, &norm_key, &norm_query, &norm_conv, &conv, &slots}) ||
      !batch_disjoint(work, meta) || !batch_disjoint(X, meta) || !batch_disjoint(state, meta)) {
    return invalid_argument("invalid PLE gate shapes or aliasing");
  }
  IGNIS_RETURN_IF_ERROR(validate_sequence_state(meta, slots, t, state.dim(0)));
  const double scale = 1.0 / std::sqrt(double(h));
  for (int64_t i = 0; i < t; ++i) {
    auto* gv = work.data_as<float>() + i * work.stride(0);
    for (int64_t k = 0; k < w; k += h) {
      auto* kn = gv + w + k;
      auto* qn = gv + 2 * w + k;
      rmsnorm1p(key.data_as<float>() + i * key.stride(0) + k, norm_key, h, eps, kn, k);
      rmsnorm1p(X.data_as<float>() + i * X.stride(0) + k, norm_query, h, eps, qn, k);
      double dot = 0;
      for (int64_t j = 0; j < h; ++j) dot += double(kn[j]) * qn[j];
      const auto gamma = dot * scale;
      const auto transformed = gamma == 0 ? 0 : std::copysign(std::sqrt(std::max(std::abs(gamma), 1e-6)), gamma);
      const auto gate = sigmoid(transformed);
      for (int64_t j = 0; j < h; ++j) {
        gv[k + j] = static_cast<float>(gate * val.data_as<float>()[i * val.stride(0) + j]);
      }
      rmsnorm1p(gv + k, norm_conv, h, eps, kn, k);
    }
  }
  const auto* starts = meta.query_start_loc.data_as<int32_t>();
  const auto* lens = meta.seq_lens.data_as<int32_t>();
  const auto* slot_ids = slots.data_as<int32_t>();
  return pool_.parallel_for(w, [&](int64_t first, int64_t last) {
    for (int64_t b = 0; b < meta.num_seqs; ++b) {
      auto* ring = state.data_as<float>() + slot_ids[b] * state.stride(0);
      int64_t pos = lens[b] - (starts[b + 1] - starts[b]);
      for (auto i = starts[b]; i < starts[b + 1]; ++i, ++pos) {
        const auto* gv = work.data_as<float>() + i * work.stride(0);
        const auto* normalized = gv + w;
        auto* dst = X.data_as<float>() + i * X.stride(0);
        for (auto c = first; c < last; ++c) {
          const float cv = conv_channel(ring, pos, depth, w, c, normalized[c], conv, taps, dilation);
          ring[(pos % depth) * w + c] = normalized[c];
          const float ple = static_cast<float>(double(gv[c]) + cv);
          dst[c] = static_cast<float>(double(dst[c]) + ple);
        }
      }
    }
  });
}

}  // namespace ignis::detail
