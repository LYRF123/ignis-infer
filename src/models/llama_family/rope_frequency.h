#pragma once

#include <cmath>
#include <numbers>

#include "ignis/models/model_config.h"

namespace ignis::detail {

inline float rope_inverse_frequency(const ModelConfig& cfg, int64_t index) {
  const float theta = static_cast<float>(cfg.rope.theta);
  const float width = static_cast<float>(cfg.head_dim);
  const float inv = 1.0f / std::pow(theta, static_cast<float>(2 * index) / width);
  if (cfg.rope.type != RopeType::kLlama3 || !std::isfinite(inv)) return inv;

  const float factor = static_cast<float>(cfg.rope.factor);
  const float low = static_cast<float>(cfg.rope.low_freq_factor);
  const float high = static_cast<float>(cfg.rope.high_freq_factor);
  const float original = static_cast<float>(cfg.rope.original_max_position_embeddings);
  const float wavelength = (2.0f * std::numbers::pi_v<float>) / inv;
  if (wavelength > original / low) return inv / factor;
  if (wavelength < original / high) return inv;

  const float smooth = (original / wavelength - low) / (high - low);
  return (1.0f - smooth) * inv / factor + smooth * inv;
}

inline bool finite_rope_angles(float inverse_frequency, int64_t max_position) {
  return std::isfinite(inverse_frequency) &&
         std::isfinite(static_cast<float>(max_position) * inverse_frequency);
}

}  // namespace ignis::detail
