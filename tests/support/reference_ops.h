#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace ignis::test {

std::vector<float> reference_linear(std::span<const float> x, std::span<const float> weights,
                                    std::span<const float> bias, size_t width);
std::vector<float> reference_norm(std::span<const float> x, std::span<const float> weight, float eps);
std::vector<float> reference_attention(std::span<const float> q, std::span<const float> keys,
                                       std::span<const float> values, size_t positions, size_t heads,
                                       size_t head, float scale);

}  // namespace ignis::test
