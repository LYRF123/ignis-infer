#pragma once

#include <span>
#include <vector>

namespace ignis::test {

float reference_causal_conv(std::span<const float> sequence, std::span<const float> weight,
                            int position, int dilation);
std::vector<float> reference_norm1p(std::span<const float> values, std::span<const float> weights,
                                    int width, float eps);
std::vector<float> reference_delta_step(std::span<float> state, std::span<const float> q,
    std::span<const float> k, std::span<const float> v, float beta, float g);
double reference_sigmoid(double x);

}  // namespace ignis::test
