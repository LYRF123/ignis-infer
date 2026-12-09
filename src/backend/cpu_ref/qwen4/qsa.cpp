#include "backend/cpu_ref/qwen4/qwen4_ops_cpu.h"

#include <limits>

#include "backend/cpu_ref/qwen4/common.h"

namespace ignis::detail {
namespace {

bool rope_valid(const TensorView& cos, const TensorView& sin, int64_t width, int64_t length) {
  return cpu_dense(cos, DType::kF32, 2) && cpu_dense(sin, DType::kF32, 2) &&
         cos.shape() == sin.shape() && cos.dim(0) >= length && cos.dim(1) > 0 && cos.dim(1) <= width / 2;
}

void rotate(float* x, const TensorView& cos, const TensorView& sin, int64_t pos) {
  const auto half = cos.dim(1);
  const auto* c = cos.data_as<float>() + pos * half;
  const auto* s = sin.data_as<float>() + pos * half;
  for (int64_t i = 0; i < half; ++i) {
    const double a = x[i], b = x[i + half];
    x[i] = static_cast<float>(a * c[i] - b * s[i]);
    x[i + half] = static_cast<float>(b * c[i] + a * s[i]);
  }
}

double dot(const float* x, const float* y, int64_t width) {
  double value = 0;
  for (int64_t d = 0; d < width; ++d) value += double(x[d]) * y[d];
  return value;
}

struct Score {
  float value;
  int32_t group;
};

bool better(const Score& a, const Score& b) {
  if (a.value != b.value) return a.value > b.value;
  return a.group < b.group;
}

bool index_tensor(const TensorView& view) {
  return cpu_dense(view, DType::kF32, 3) && view.dim(0) > 0 && view.dim(1) > 0 && view.dim(2) > 0;
}

}  // namespace

Status CpuRefQwen4Ops::qsa_prepare(const TensorView& qg, const TensorView& kr, const TensorView& v,
    const TensorView& q_norm, const TensorView& k_norm, float eps, const TensorView& cos,
    const TensorView& sin, const AttentionMetadata& meta, const TensorView& q,
    const TensorView& kc, const TensorView& vc) {
  if (!index_tensor(q) || !cache_pair(kc, vc)) return invalid_argument("invalid QSA query or cache");
  const auto t = q.dim(0), hq = q.dim(1), d = q.dim(2), hk = kc.dim(2);
  if (q.numel() > INT64_MAX / 2 || 2 * hq > INT64_MAX / d ||
      kc.dim(3) != d || hq % hk || !f32_matrix(qg, t, 2 * hq * d) ||
      !f32_matrix(kr, t, hk * d) || !f32_matrix(v, t, hk * d) ||
      !weight_vector(q_norm, d) || !weight_vector(k_norm, d) || !valid_eps(eps) ||
      !rope_valid(cos, sin, d, meta.max_seq_len)) {
    return invalid_argument("invalid QSA projection shapes or RoPE");
  }
  for (const auto* out : {&q, &kc, &vc}) {
    if (!disjoint(*out, {&qg, &kr, &v, &q_norm, &k_norm, &cos, &sin}) || !batch_disjoint(*out, meta)) {
      return invalid_argument("QSA projection aliases output");
    }
  }
  if (!disjoint(q, {&kc, &vc})) return invalid_argument("overlapping QSA outputs");
  IGNIS_RETURN_IF_ERROR(validate_attention_metadata(meta, t, kc.dim(0), kc.dim(1)));
  // Qwen4 requires a fresh KV write for each token. Validate before dispatch.
  const auto* mapping = meta.slot_mapping.data_as<int32_t>();
  const auto* positions = meta.positions.data_as<int32_t>();
  for (int64_t i = 0; i < t; ++i) {
    if (mapping[i] < 0) return invalid_argument("QSA requires a KV write slot");
  }
  if (!meta.prevalidated_kv_writes.is_verified_for(meta)) {
    IGNIS_RETURN_IF_ERROR(validate_raw_kv_writes(meta, kc.dim(0), kc.dim(1)));
  }
  return pool_.parallel_for(t, [&](int64_t first, int64_t last) {
    for (auto i = first; i < last; ++i) {
      for (int64_t h = 0; h < hq; ++h) {
        auto* out = q.data_as<float>() + (i * hq + h) * d;
        rmsnorm1p(qg.data_as<float>() + i * qg.stride(0) + 2 * h * d, q_norm, d, eps, out);
        rotate(out, cos, sin, positions[i]);
      }
      const auto slot = mapping[i];
      for (int64_t h = 0; h < hk; ++h) {
        auto* out = kc.data_as<float>() + (slot * hk + h) * d;
        rmsnorm1p(kr.data_as<float>() + i * kr.stride(0) + h * d, k_norm, d, eps, out);
        rotate(out, cos, sin, positions[i]);
      }
      std::copy_n(v.data_as<float>() + i * v.stride(0), hk * d, vc.data_as<float>() + slot * hk * d);
    }
  });
}

Status CpuRefQwen4Ops::indexer_prepare(const TensorView& iqk, const TensorView& q_norm, const TensorView& k_norm,
    float eps, const TensorView& cos, const TensorView& sin, const AttentionMetadata& meta,
    const TensorView& slots, const TensorView& tail, const TensorView& iq, const TensorView& cache) {
  if (!index_tensor(iq) || !index_tensor(cache) || !cpu_dense(tail, DType::kF32, 3)) {
    return invalid_argument("invalid index projection layouts");
  }
  const auto t = iq.dim(0), heads = iq.dim(1), d = iq.dim(2), group = tail.dim(1);
  if (group <= 0 || cache.dim(1) > INT64_MAX / group || heads >= INT64_MAX / d ||
      tail.dim(2) != d || cache.dim(2) != d || !f32_matrix(iqk, t, (heads + 1) * d) ||
      !weight_vector(q_norm, d) || !weight_vector(k_norm, d) || !valid_eps(eps) ||
      !rope_valid(cos, sin, d, meta.max_seq_len) ||
      !disjoint(iq, {&iqk, &q_norm, &k_norm, &cos, &sin, &slots, &tail, &cache}) ||
      !disjoint(tail, {&iqk, &q_norm, &k_norm, &cos, &sin, &slots, &cache}) ||
      !disjoint(cache, {&iqk, &q_norm, &k_norm, &cos, &sin, &slots}) ||
      !batch_disjoint(iq, meta) || !batch_disjoint(tail, meta) || !batch_disjoint(cache, meta)) {
    return invalid_argument("invalid index projection shapes or aliasing");
  }
  const auto bs = cache.dim(1) * group;
  IGNIS_RETURN_IF_ERROR(validate_sequence_state(meta, slots, t, tail.dim(0)));
  IGNIS_RETURN_IF_ERROR(validate_attention_metadata(meta, t, cache.dim(0), bs));
  if (!meta.prevalidated_kv_writes.is_verified_for(meta)) {
    IGNIS_RETURN_IF_ERROR(validate_raw_kv_writes(meta, cache.dim(0), bs));
  }
  const auto* starts = meta.query_start_loc.data_as<int32_t>();
  const auto* positions = meta.positions.data_as<int32_t>();
  const auto* state_slots = slots.data_as<int32_t>();
  for (int64_t i = 0; i < t; ++i) {
    if (meta.slot_mapping.data_as<int32_t>()[i] < 0) return invalid_argument("missing index write slot");
  }
  for (int64_t b = 0; b < meta.num_seqs; ++b) {
    auto* ring = tail.data_as<float>() + state_slots[b] * tail.stride(0);
    for (auto i = starts[b]; i < starts[b + 1]; ++i) {
      const int64_t pos = positions[i], offset = pos % group;
      const auto* input = iqk.data_as<float>() + i * iqk.stride(0);
      for (int64_t h = 0; h < heads; ++h) {
        auto* out = iq.data_as<float>() + (i * heads + h) * d;
        rmsnorm1p(input + h * d, q_norm, d, eps, out);
        rotate(out, cos, sin, pos);
      }
      std::copy_n(input + heads * d, d, ring + offset * d);
      if (offset == group - 1) {
        const auto slot = physical_slot(meta, b, pos - offset, bs) / group;
        auto* key = cache.data_as<float>() + slot * d;
        for (int64_t j = 0; j < d; ++j) {
          double sum = 0;
          for (int64_t g = 0; g < group; ++g) sum += ring[g * d + j];
          key[j] = static_cast<float>(sum / group);
        }
        rmsnorm1p(key, k_norm, d, eps, key);
        rotate(key, cos, sin, pos - offset);
      }
    }
  }
  return {};
}

Status CpuRefQwen4Ops::indexer_select(const TensorView& iq, const TensorView& cache,
    const AttentionMetadata& meta, int32_t budget, int32_t group, const TensorView& work,
    const TensorView& sel, const TensorView& count) {
  if (!index_tensor(iq) || !index_tensor(cache) || iq.dim(2) != cache.dim(2) || group <= 0 ||
      budget < group || budget % group || cache.dim(1) > INT64_MAX / group ||
      !cpu_rows(sel, DType::kI32) || sel.dim(0) != iq.dim(0) ||
      sel.dim(1) != int64_t{budget} + group - 1 ||
      !cpu_dense(count, DType::kI32, 1) || count.dim(0) != iq.dim(0) ||
      !disjoint(work, {&iq, &cache, &sel, &count}) || !disjoint(sel, {&iq, &cache, &count}) ||
      !disjoint(count, {&iq, &cache}) || !batch_disjoint(work, meta) || !batch_disjoint(sel, meta) ||
      !batch_disjoint(count, meta)) return invalid_argument("invalid index selection layout");
  const auto bs = cache.dim(1) * group, dim = iq.dim(2);
  IGNIS_RETURN_IF_ERROR(validate_attention_metadata(meta, iq.dim(0), cache.dim(0), bs));
  const auto max_groups = meta.max_seq_len / group;
  const auto workers = pool_.size();
  const auto bytes = workspace_bytes(meta.num_tokens, meta.max_seq_len);
  if (work.dtype() != DType::kU8 || !workspace_valid(work, bytes, alignof(Score))) return invalid_argument("short index work buffer");
  if (!meta.kv_slot_state.empty()) {
    if (meta.kv_slot_state.size() != static_cast<size_t>(cache.dim(0) * bs)) {
      return invalid_argument("invalid index slot state size");
    }
    IGNIS_RETURN_IF_ERROR(validate_kv_access(meta, bs, meta.kv_slot_state, false));
  }
  const auto keep = budget / group;
  const float scale = std::sqrt(static_cast<float>(dim));
  return pool_.parallel_for(workers, [&](int64_t first, int64_t last) {
    for (auto worker = first; worker < last; ++worker) {
      auto* scores = static_cast<Score*>(work.data()) + worker * max_groups;
      for (auto t = worker; t < iq.dim(0); t += workers) {
        const auto b = token_sequence(meta, t);
        const int64_t pos = meta.positions.data_as<int32_t>()[t];
        const auto groups = (pos + 1) / group;
        auto* out = sel.data_as<int32_t>() + t * sel.stride(0);
        int32_t n = 0;
        if (groups <= keep) {
          for (int64_t p = 0; p <= pos; ++p) out[n++] = static_cast<int32_t>(p);
        } else {
          for (int64_t g = 0; g < groups; ++g) {
            const auto slot = physical_slot(meta, b, g * group, bs) / group;
            const auto* key = cache.data_as<float>() + slot * dim;
            float score = 0;
            for (int64_t h = 0; h < iq.dim(1); ++h) {
              const auto* query = iq.data_as<float>() + (t * iq.dim(1) + h) * dim;
              score += std::max(0.0f, static_cast<float>(dot(query, key, dim)));
            }
            scores[g] = {score / scale, static_cast<int32_t>(g)};
          }
          std::partial_sort(scores, scores + keep, scores + groups, better);
          std::sort(scores, scores + keep, [](Score x, Score y) { return x.group < y.group; });
          for (int64_t g = 0; g < keep; ++g) {
            for (int32_t j = 0; j < group; ++j) out[n++] = scores[g].group * group + j;
          }
          for (auto p = groups * group; p <= pos; ++p) out[n++] = static_cast<int32_t>(p);
        }
        count.data_as<int32_t>()[t] = n;
        std::fill(out + n, out + sel.dim(1), -1);
      }
    }
  });
}

Status CpuRefQwen4Ops::indexed_attention(const TensorView& q, const TensorView& kc, const TensorView& vc,
    const AttentionMetadata& meta, const TensorView& sel, const TensorView& count, float scale,
    const TensorView& gate, const TensorView& work, const TensorView& out) {
  if (!index_tensor(q) || !cache_pair(kc, vc) || !cpu_rows(sel, DType::kI32) ||
      !cpu_dense(count, DType::kI32, 1) || !valid_eps(scale) || !gate.defined() ||
      gate.device() != Device::cpu() || gate.dtype() != DType::kF32 || gate.rank() != 3) {
    return invalid_argument("invalid indexed attention layout");
  }
  const auto t = q.dim(0), hq = q.dim(1), hk = kc.dim(2), d = q.dim(2), bs = kc.dim(1);
  if (hq % hk || kc.dim(3) != d || sel.dim(0) != t || count.dim(0) != t ||
      gate.shape() != q.shape() || gate.stride(2) != 1 || gate.stride(1) < d ||
      gate.stride(0) < (hq - 1) * gate.stride(1) + d || !f32_matrix(out, t, hq * d) ||
      !disjoint(out, {&q, &kc, &vc, &sel, &count, &gate, &work}) ||
      !disjoint(work, {&q, &kc, &vc, &sel, &count, &gate}) ||
      !batch_disjoint(out, meta) || !batch_disjoint(work, meta)) {
    return invalid_argument("invalid indexed attention shapes or aliasing");
  }
  IGNIS_RETURN_IF_ERROR(validate_attention_metadata(meta, t, kc.dim(0), bs));
  if (work.dtype() != DType::kU8 ||
      !workspace_valid(work, workspace_bytes(meta.num_tokens, meta.max_seq_len), alignof(double))) {
    return invalid_argument("short attention work buffer");
  }
  const auto* counts = count.data_as<int32_t>();
  for (int64_t i = 0; i < t; ++i) {
    const auto pos = meta.positions.data_as<int32_t>()[i];
    const auto* positions = sel.data_as<int32_t>() + i * sel.stride(0);
    if (counts[i] <= 0 || counts[i] > sel.dim(1) || counts[i] > int64_t{pos} + 1) {
      return invalid_argument("invalid selected count");
    }
    const auto b = token_sequence(meta, i);
    int32_t prev = -1;
    for (int64_t j = 0; j < counts[i]; ++j) {
      if (positions[j] <= prev || positions[j] > pos) return invalid_argument("invalid selected position");
      prev = positions[j];
      if (!meta.kv_slot_state.empty()) {
        const auto slot = physical_slot(meta, b, prev, bs);
        if (static_cast<size_t>(slot) >= meta.kv_slot_state.size() || !meta.kv_slot_state[slot]) {
          return invalid_argument("indexed attention reads unwritten KV");
        }
      }
    }
  }
  const auto workers = pool_.size();
  return pool_.parallel_for(workers, [&](int64_t first, int64_t last) {
    for (auto worker = first; worker < last; ++worker) {
      auto* scores = static_cast<double*>(work.data()) + worker * meta.max_seq_len;
      for (auto item = worker; item < t * hq; item += workers) {
        const auto i = item / hq, h = item % hq, g = h / (hq / hk);
        const auto b = token_sequence(meta, i);
        const auto* positions = sel.data_as<int32_t>() + i * sel.stride(0);
        const auto* query = q.data_as<float>() + item * d;
        auto max_score = -std::numeric_limits<double>::infinity();
        for (int32_t j = 0; j < counts[i]; ++j) {
          const auto slot = physical_slot(meta, b, positions[j], bs);
          scores[j] = dot(query, kc.data_as<float>() + (slot * hk + g) * d, d) * scale;
          max_score = std::max(max_score, scores[j]);
        }
        double denom = 0;
        for (int32_t j = 0; j < counts[i]; ++j) {
          scores[j] = std::exp(scores[j] - max_score);
          denom += scores[j];
        }
        const auto* gates = gate.data_as<float>() + i * gate.stride(0) + h * gate.stride(1);
        auto* dst = out.data_as<float>() + i * out.stride(0) + h * d;
        constexpr int64_t kTile = 32;
        for (int64_t col = 0; col < d; col += kTile) {
          const auto cols = std::min(kTile, d - col);
          double sum[kTile]{};
          for (int32_t j = 0; j < counts[i]; ++j) {
            const auto slot = physical_slot(meta, b, positions[j], bs);
            const auto* values = vc.data_as<float>() + (slot * hk + g) * d + col;
            for (int64_t k = 0; k < cols; ++k) sum[k] += scores[j] * values[k];
          }
          for (int64_t k = 0; k < cols; ++k) {
            dst[col + k] = static_cast<float>((sum[k] / denom) * sigmoid(gates[col + k]));
          }
        }
      }
    }
  });
}

}  // namespace ignis::detail
