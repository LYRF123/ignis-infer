#include "ignis/backend/cpu_ref_backend.h"

#include <algorithm>
#include <cmath>

#include "backend/cpu_ref/kernels.h"
#include "backend/cpu_ref/validate.h"

namespace ignis {
namespace {

template <class W>
void rotate(const float* input, float* output, const W* weights, int64_t width,
            const float* cos, const float* sin, float eps) {
  double inv = 1.0;
  if (weights) {
    double sum = 0;
    for (int64_t i = 0; i < width; ++i) sum += double(input[i]) * input[i];
    inv = 1.0 / std::sqrt(sum / width + eps);
  }
  const auto half = width / 2;
  if (weights) {
    for (int64_t i = 0; i < half; ++i) {
      const float x = static_cast<float>(input[i] * inv) * detail::weight_value(weights[i]);
      const float y = static_cast<float>(input[i + half] * inv) *
                      detail::weight_value(weights[i + half]);
      output[i] = x * cos[i] + (-y) * sin[i];
      output[i + half] = y * cos[i] + x * sin[i];
    }
  } else {
    for (int64_t i = 0; i < half; ++i) {
      const float x = input[i];
      const float y = input[i + half];
      output[i] = x * cos[i] + (-y) * sin[i];
      output[i + half] = y * cos[i] + x * sin[i];
    }
  }
}

}  // namespace

Status CpuRefBackend::qk_norm_rope_kv_write(const TensorView& qkv, const TensorView& q_norm,
                                            const TensorView& k_norm, float eps,
                                            const TensorView& cos, const TensorView& sin,
                                            const AttentionMetadata& meta, const TensorView& q,
                                            const TensorView& k, const TensorView& v) {
  using namespace detail;
  if (!cpu_rows(qkv, DType::kF32) || !cpu_dense(q, DType::kF32, 3) || !cache_pair(k, v) ||
      !cpu_dense(cos, DType::kF32, 2) || !cpu_dense(sin, DType::kF32, 2) ||
      cos.shape() != sin.shape() || cos.dim(0) <= 0 || !cpu_dense(meta.positions, DType::kI32, 1) ||
      !cpu_dense(meta.slot_mapping, DType::kI32, 1)) {
    return invalid_argument("rope/KV tensor layouts");
  }
  const auto tokens = q.dim(0);
  const auto hq = q.dim(1);
  const auto hkv = k.dim(2);
  const auto width = q.dim(2);
  const auto blocks = k.dim(0) * k.dim(1);
  int64_t needed;
  if (hq <= 0 || width <= 0 || width % 2 || width != k.dim(3) ||
      __builtin_mul_overflow(hq, width, &needed) ||
      __builtin_add_overflow(needed, 2 * hkv * width, &needed) ||
      qkv.dim(1) != needed || qkv.dim(0) != tokens || cos.dim(1) != width / 2 ||
      meta.num_tokens != tokens || meta.positions.dim(0) != tokens ||
      meta.slot_mapping.dim(0) != tokens || q_norm.defined() != k_norm.defined() ||
      (q_norm.defined() && (!weight_dense(q_norm, 1) || !weight_dense(k_norm, 1) ||
          q_norm.dim(0) != width || k_norm.dim(0) != width || !std::isfinite(eps) || eps <= 0))) {
    return invalid_argument("rope/KV dimensions or normalization");
  }
  for (const auto* output : {&q, &k, &v}) {
    if (!disjoint(*output, {&qkv, &q_norm, &k_norm, &cos, &sin,
                            &meta.positions, &meta.slot_mapping})) {
      return invalid_argument("rope/KV input aliases output");
    }
  }
  if (!disjoint(q, {&k, &v})) return invalid_argument("rope/KV outputs overlap");
  const auto* pos = meta.positions.data_as<int32_t>();
  const auto* slots = meta.slot_mapping.data_as<int32_t>();
  for (int64_t t = 0; t < tokens; ++t) {
    if (pos[t] < 0 || pos[t] >= cos.dim(0) || slots[t] < -1 || slots[t] >= blocks) {
      return out_of_range("rope position or KV slot");
    }
  }
  // Only LlamaFamilyModel may mint prevalidated_kv_writes for this exact AttentionMetadata.
  if (!meta.prevalidated_kv_writes.is_verified_for(meta)) {
    IGNIS_RETURN_IF_ERROR(validate_raw_kv_writes(meta, k.dim(0), k.dim(1)));
  }
  const auto* input = qkv.data_as<float>();
  const auto* cos_data = cos.data_as<float>();
  const auto* sin_data = sin.data_as<float>();
  auto* q_data = q.data_as<float>();
  auto* k_data = k.data_as<float>();
  auto* v_data = v.data_as<float>();

  dispatch_weight(q_norm.dtype(), [&]<class W> {
    const auto* weights = q_norm.defined() ? q_norm.data_as<W>() : nullptr;
    for (int64_t t = 0; t < tokens; ++t) {
      const auto* row = input + t * qkv.stride(0);
      const auto phase = pos[t] * (width / 2);
      for (int64_t head = 0; head < hq; ++head) {
        rotate(row + head * width, q_data + (t * hq + head) * width, weights, width,
               cos_data + phase, sin_data + phase, eps);
      }
    }
  });
  dispatch_weight(k_norm.dtype(), [&]<class W> {
    const auto* weights = k_norm.defined() ? k_norm.data_as<W>() : nullptr;
    for (int64_t t = 0; t < tokens; ++t) {
      if (slots[t] == -1) continue;
      const auto* keys = input + t * qkv.stride(0) + hq * width;
      const auto phase = pos[t] * (width / 2);
      const auto offset = slots[t] * hkv * width;
      for (int64_t head = 0; head < hkv; ++head) {
        rotate(keys + head * width, k_data + offset + head * width, weights, width,
               cos_data + phase, sin_data + phase, eps);
      }
      std::copy_n(keys + hkv * width, hkv * width, v_data + offset);
    }
  });
  return {};
}

}  // namespace ignis
