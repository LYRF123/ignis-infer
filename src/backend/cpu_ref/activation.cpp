#include "ignis/backend/cpu_ref_backend.h"

#include <cmath>

#include "backend/cpu_ref/validate.h"

namespace ignis {

Status CpuRefBackend::silu_mul(const TensorView& x, const TensorView& out) {
  using namespace detail;
  if (!cpu_rows(x, DType::kF32) || !cpu_dense(out, DType::kF32, 2) ||
      x.dim(0) != out.dim(0) || x.dim(1) % 2 || x.dim(1) / 2 != out.dim(1) ||
      overlaps(x, out)) {
    return invalid_argument("silu_mul layouts or aliasing");
  }
  if (!out.numel()) return {};
  const auto* input = x.data_as<float>();
  auto* output = out.data_as<float>();
  const auto width = out.dim(1);
  for (int64_t t = 0; t < x.dim(0); ++t) {
    const auto* row = input + t * x.stride(0);
    for (int64_t i = 0; i < width; ++i) {
      const double gate = row[i];
      output[t * width + i] = static_cast<float>(gate / (1.0 + std::exp(-gate)) * row[width + i]);
    }
  }
  return {};
}

}  // namespace ignis
