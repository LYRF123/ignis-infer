#include "backend/cpu_ref/qwen4/qwen4_ops_cpu.h"

#include "backend/cpu_ref/qwen4/common.h"

namespace ignis::detail {
namespace {

bool f32_heads(const TensorView& x) {
  return x.defined() && x.dtype() == DType::kF32 && x.device() == Device::cpu() && x.rank() == 3 &&
         x.dim(1) > 0 && x.dim(2) > 0 && x.stride(2) == 1 &&
         x.stride(1) >= x.dim(2) && x.stride(0) >= (x.dim(1) - 1) * x.stride(1) + x.dim(2);
}

}  // namespace

Status CpuRefQwen4Ops::gated_delta_rule(const TensorView& q, const TensorView& k, const TensorView& v,
    const TensorView& b, const TensorView& a, const TensorView& A_log, const TensorView& dt_bias,
    const AttentionMetadata& meta, const TensorView& slots, const TensorView& S, const TensorView& o) {
  if (!f32_heads(q) || !f32_heads(k) || !f32_heads(v) || !cpu_dense(o, DType::kF32, 3) ||
      !cpu_dense(S, DType::kF32, 4)) return invalid_argument("invalid delta-rule layouts");
  const auto t = q.dim(0), hk = q.dim(1), dk = q.dim(2), hv = v.dim(1), dv = v.dim(2);
  if (q.shape() != k.shape() || v.dim(0) != t || o.shape() != v.shape() || hv % hk ||
      S.dim(1) != hv || S.dim(2) != dk || S.dim(3) != dv || !f32_matrix(a, t, hv) ||
      !f32_matrix(b, t, hv) || !weight_vector(A_log, hv) || !weight_vector(dt_bias, hv) ||
      !disjoint(o, {&q, &k, &v, &b, &a, &A_log, &dt_bias, &slots, &S}) ||
      !disjoint(S, {&q, &k, &v, &b, &a, &A_log, &dt_bias, &slots}) ||
      !batch_disjoint(S, meta) || !batch_disjoint(o, meta)) {
    return invalid_argument("invalid delta-rule shapes or aliasing");
  }
  IGNIS_RETURN_IF_ERROR(validate_sequence_state(meta, slots, t, S.dim(0)));
  const auto* starts = meta.query_start_loc.data_as<int32_t>();
  const auto* ids = slots.data_as<int32_t>();
  const double query_scale = 1.0 / std::sqrt(double(dk));
  return pool_.parallel_for(int64_t{meta.num_seqs} * hv, [&](int64_t first, int64_t last) {
    for (auto item = first; item < last; ++item) {
      const auto seq = item / hv, head = item % hv, kh = head / (hv / hk);
      auto* state = S.data_as<float>() + ids[seq] * S.stride(0) + head * S.stride(1);
      const double neg_A = -std::exp(double(read_weight(A_log, head)));
      for (auto token = starts[seq]; token < starts[seq + 1]; ++token) {
        const auto* query = q.data_as<float>() + token * q.stride(0) + kh * q.stride(1);
        const auto* key = k.data_as<float>() + token * k.stride(0) + kh * k.stride(1);
        const auto* value = v.data_as<float>() + token * v.stride(0) + head * v.stride(1);
        auto* out = o.data_as<float>() + token * o.stride(0) + head * o.stride(1);
        const auto q_inv = query_scale / std::sqrt(square_sum(query, dk) + 1e-6);
        const auto k_inv = 1.0 / std::sqrt(square_sum(key, dk) + 1e-6);
        const float beta = static_cast<float>(sigmoid(b.data_as<float>()[token * b.stride(0) + head]));
        const double dt = double(a.data_as<float>()[token * a.stride(0) + head]) + read_weight(dt_bias, head);
        const auto softplus = dt > 20.0 ? dt : std::log1p(std::exp(dt));
        const float g = static_cast<float>(neg_A * softplus);
        const double decay = std::exp(double(g));
        constexpr int64_t kTile = 32;
        for (int64_t col = 0; col < dv; col += kTile) {
          const auto cols = std::min(kTile, dv - col);
          double delta[kTile]{}, sum[kTile]{};
          for (int64_t i = 0; i < dk; ++i) {
            const float ki = static_cast<float>(double(key[i]) * k_inv);
            const auto* row = state + i * dv + col;
            for (int64_t j = 0; j < cols; ++j) delta[j] += (double(row[j]) * decay) * ki;
          }
          for (int64_t j = 0; j < cols; ++j) delta[j] = double(beta) * (double(value[col + j]) - delta[j]);
          for (int64_t i = 0; i < dk; ++i) {
            const float ki = static_cast<float>(double(key[i]) * k_inv);
            const float qi = static_cast<float>(double(query[i]) * q_inv);
            auto* row = state + i * dv + col;
            for (int64_t j = 0; j < cols; ++j) {
              row[j] = static_cast<float>(double(row[j]) * decay + double(ki) * delta[j]);
              sum[j] += double(row[j]) * qi;
            }
          }
          for (int64_t j = 0; j < cols; ++j) out[col + j] = static_cast<float>(sum[j]);
        }
      }
    }
  });
}

Status CpuRefQwen4Ops::gated_rmsnorm(const TensorView& o, const TensorView& z, const TensorView& w,
                                     float eps, Qwen4GateAct act, const TensorView& y) {
  if (!f32_heads(o) || !f32_heads(z) || !f32_heads(y) || o.shape() != z.shape() ||
      o.shape() != y.shape() || !weight_vector(w, o.dim(2)) || !valid_eps(eps) ||
      (act != Qwen4GateAct::kSigmoid && act != Qwen4GateAct::kSilu) || !disjoint(y, {&o, &z, &w})) {
    return invalid_argument("invalid gated RMSNorm");
  }
  return pool_.parallel_for(o.dim(0) * o.dim(1), [&](int64_t first, int64_t last) {
    for (auto item = first; item < last; ++item) {
      const auto t = item / o.dim(1), h = item % o.dim(1), width = o.dim(2);
      const auto* input = o.data_as<float>() + t * o.stride(0) + h * o.stride(1);
      const auto* gate = z.data_as<float>() + t * z.stride(0) + h * z.stride(1);
      auto* out = y.data_as<float>() + t * y.stride(0) + h * y.stride(1);
      const double inv = 1.0 / std::sqrt(square_sum(input, width) / width + eps);
      for (int64_t i = 0; i < width; ++i) {
        const float normalized = static_cast<float>(double(input[i]) * inv);
        const auto value = act == Qwen4GateAct::kSigmoid ? sigmoid(gate[i]) : silu(gate[i]);
        out[i] = static_cast<float>(double(normalized) * read_weight(w, i) * value);
      }
    }
  });
}

}  // namespace ignis::detail
