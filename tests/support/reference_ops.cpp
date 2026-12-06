#include "support/reference_ops.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>

namespace ignis::test {

std::vector<float> reference_linear(std::span<const float> x, std::span<const float> weights,
                                    std::span<const float> bias, size_t width) {
  std::vector<float> result;
  const size_t rows = weights.size() / width;
  for (size_t i = 0; i < x.size() / width; ++i) {
    for (size_t n = 0; n < rows; ++n) {
      const double dot = std::inner_product(x.begin() + i * width, x.begin() + (i + 1) * width,
          weights.begin() + n * width, 0.0, std::plus<>(), [](double a, double b) { return a * b; });
      result.push_back(static_cast<float>(dot + (bias.empty() ? 0.0 : bias[n])));
    }
  }
  return result;
}

std::vector<float> reference_norm(std::span<const float> x, std::span<const float> weight, float eps) {
  std::vector<float> out(x.size());
  const size_t width = weight.size();
  for (size_t row = 0; row < x.size(); row += width) {
    const auto input = x.subspan(row, width);
    const double squares = std::accumulate(input.begin(), input.end(), 0.0,
        [](double sum, double value) { return sum + value * value; });
    const double inverse = 1 / std::sqrt(squares / width + eps);
    for (size_t i = 0; i < width; ++i) out[row + i] = static_cast<float>(input[i] * inverse) * weight[i];
  }
  return out;
}

std::vector<float> reference_attention(std::span<const float> q, std::span<const float> keys,
                                       std::span<const float> values, size_t positions, size_t heads,
                                       size_t head, float scale) {
  std::vector<double> scores;
  const auto dim = q.size();
  for (size_t pos = 0; pos < positions; ++pos) {
    const auto k = keys.subspan((pos * heads + head) * dim, dim);
    const double dot = std::inner_product(q.begin(), q.end(), k.begin(), 0.0, std::plus<>(),
                                          [](double a, double b) { return a * b; });
    scores.push_back(dot * scale);
  }
  const double max = *std::max_element(scores.begin(), scores.end());
  for (auto& s : scores) s = std::exp(s - max);
  const double sum = std::accumulate(scores.begin(), scores.end(), 0.0);
  std::vector<float> out(dim);
  for (size_t i = 0; i < dim; ++i) {
    double item = 0;
    for (size_t pos = 0; pos < positions; ++pos) item += scores[pos] * values[(pos * heads + head) * dim + i];
    out[i] = static_cast<float>(item / sum);
  }
  return out;
}

}  // namespace ignis::test
