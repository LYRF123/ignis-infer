#include "ignis/models/rope.h"

#include <cmath>
#include "models/llama_family/rope_frequency.h"

namespace ignis {

std::vector<float> compute_inv_freq(const ModelConfig& cfg) {
  if (cfg.head_dim <= 0 || cfg.head_dim % 2 != 0 || cfg.head_dim > INT32_MAX) return {};
  std::vector<float> result(static_cast<size_t>(cfg.head_dim / 2));
  for (size_t i = 0; i < result.size(); ++i) {
    result[i] = detail::rope_inverse_frequency(cfg, static_cast<int64_t>(i));
  }
  return result;
}

static Result<RopeTables> build_tables(const ModelConfig& cfg, int32_t max_seq_len, Allocator& alloc) {
  if (alloc.device() != Device::cpu()) return unimplemented("RoPE tables require CPU allocation");
  if (max_seq_len <= 0 || max_seq_len > cfg.max_position_embeddings) {
    return invalid_argument("invalid RoPE table length");
  }
  const Shape shape{max_seq_len, cfg.head_dim / 2};
  const auto items = static_cast<size_t>(shape.numel());
  if (items > SIZE_MAX / (2 * sizeof(float))) return resource_exhausted("RoPE table size overflow");
  const auto inv = compute_inv_freq(cfg);
  for (const float frequency : inv) {
    if (!detail::finite_rope_angles(frequency, cfg.max_position_embeddings - 1)) {
      return invalid_argument("non-finite RoPE frequency or angle");
    }
  }
  RopeTables tables;
  IGNIS_ASSIGN_OR_RETURN(tables.storage, Buffer::allocate(alloc, 2 * items * sizeof(float)));
  IGNIS_ASSIGN_OR_RETURN(tables.cos, tables.storage.view(DType::kF32, shape));
  IGNIS_ASSIGN_OR_RETURN(tables.sin, tables.storage.view(DType::kF32, shape, items * sizeof(float)));
  auto* cos = tables.cos.data_as<float>();
  auto* sin = tables.sin.data_as<float>();
  for (int32_t pos = 0; pos < max_seq_len; ++pos) {
    for (size_t i = 0; i < inv.size(); ++i) {
      const float angle = static_cast<float>(pos) * inv[i];
      cos[pos * inv.size() + i] = std::cos(angle);
      sin[pos * inv.size() + i] = std::sin(angle);
    }
  }
  return tables;
}

Result<RopeTables> build_rope_tables(const ModelConfig& cfg, int32_t max_seq_len, Allocator& alloc) {
  IGNIS_RETURN_IF_ERROR(cfg.validate());
  return build_tables(cfg, max_seq_len, alloc);
}

Result<RopeTables> build_partial_rope_tables(double theta, int64_t rotary_dim,
                                            int32_t max_seq_len, Allocator& alloc) {
  if (rotary_dim <= 0 || rotary_dim > INT32_MAX || rotary_dim % 2 ||
      !std::isfinite(static_cast<float>(theta)) || theta <= 0) {
    return invalid_argument("invalid partial RoPE dimensions or theta");
  }
  ModelConfig cfg;
  cfg.head_dim = rotary_dim;
  cfg.rope.theta = theta;
  cfg.max_position_embeddings = max_seq_len;
  return build_tables(cfg, max_seq_len, alloc);
}

}  // namespace ignis
