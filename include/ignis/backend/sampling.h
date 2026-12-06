#pragma once

#include <cstdint>

namespace ignis {

struct SamplingParams { float temperature = 0.f; int32_t top_k = 0; float top_p = 1.f; uint64_t seed = 0; };
uint64_t splitmix64(uint64_t x) noexcept;
double sampling_uniform(uint64_t seed, uint64_t step) noexcept;  // ((splitmix64(seed ^ splitmix64(step)) >> 11) * 0x1p-53) ∈ [0,1)

}  // namespace ignis
