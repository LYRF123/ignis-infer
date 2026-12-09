#include "support/qwen4_reference_ops.h"

#include <cmath>

namespace ignis::test {

double reference_sigmoid(double x) { return 1 / (1 + std::exp(-x)); }

float reference_causal_conv(std::span<const float> sequence, std::span<const float> weight,
                            int position, int dilation) {
  double sum = 0;
  for (size_t k = 0; k < weight.size(); ++k) {
    const auto source = position - (static_cast<int>(weight.size() - k) - 1) * dilation;
    if (source >= 0) sum += static_cast<double>(sequence[source]) * weight[k];
  }
  return static_cast<float>(sum * reference_sigmoid(sum));
}

std::vector<float> reference_norm1p(std::span<const float> values, std::span<const float> weights,
                                    int width, float eps) {
  std::vector<float> out(values.size());
  for (size_t offset = 0; offset < values.size(); offset += width) {
    double sum = 0;
    for (int i = 0; i < width; ++i) sum += static_cast<double>(values[offset + i]) * values[offset + i];
    const auto inv = 1.0 / std::sqrt(sum / width + eps);
    for (int i = 0; i < width; ++i) {
      const auto index = offset + i;
      out[index] = static_cast<float>(double(static_cast<float>(double(values[index]) * inv)) * (1.0 + weights[index]));
    }
  }
  return out;
}

std::vector<float> reference_delta_step(std::span<float> state, std::span<const float> q,
    std::span<const float> k, std::span<const float> v, float beta, float g) {
  const auto decay = std::exp(double(g));
  std::vector<double> decayed(state.size());
  for (size_t i = 0; i < state.size(); ++i) decayed[i] = decay * state[i];
  std::vector<float> out(v.size());
  for (size_t j = 0; j < v.size(); ++j) {
    double predicted = 0;
    for (size_t i = 0; i < k.size(); ++i) predicted += decayed[i * v.size() + j] * k[i];
    const auto diff = double(beta) * (v[j] - predicted);
    double value = 0;
    for (size_t i = 0; i < k.size(); ++i) {
      const auto p = i * v.size() + j;
      state[p] = static_cast<float>(decayed[p] + k[i] * diff);
      value += q[i] * double(state[p]);
    }
    out[j] = static_cast<float>(value);
  }
  return out;
}

}  // namespace ignis::test
