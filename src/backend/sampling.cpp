#include "ignis/backend/sampling.h"

namespace ignis {

uint64_t splitmix64(uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

double sampling_uniform(uint64_t seed, uint64_t step) noexcept {
  return static_cast<double>(splitmix64(seed ^ splitmix64(step)) >> 11) * 0x1p-53;
}

}  // namespace ignis
