#include "ignis/backend/cpu_ref_backend.h"

#include <cmath>

#include "backend/cpu_ref/kernels.h"
#include "backend/cpu_ref/validate.h"

namespace ignis {

Status CpuRefBackend::rmsnorm_residual(const TensorView& x, const TensorView& residual,
                                       const TensorView& weight, float eps, const TensorView& out) {
  using namespace detail;
  if (!cpu_dense(x, DType::kF32, 2) || !cpu_dense(out, DType::kF32, 2) ||
      x.shape() != out.shape() || x.dim(1) <= 0 || !weight_dense(weight, 1) ||
      weight.dim(0) != x.dim(1) || !std::isfinite(eps) || eps <= 0 ||
      (overlaps(out, x) && out.data() != x.data()) || !disjoint(out, {&residual, &weight}) ||
      (residual.defined() && (!cpu_dense(residual, DType::kF32, 2) ||
          residual.shape() != x.shape() || !disjoint(residual, {&x, &weight})))) {
    return invalid_argument("rmsnorm layouts, epsilon, or aliasing");
  }
  const auto* input = x.data_as<float>();
  auto* res = residual.defined() ? residual.data_as<float>() : nullptr;
  auto* output = out.data_as<float>();
  const auto width = x.dim(1);
  dispatch_weight(weight.dtype(), [&]<class W> {
    const auto* weights = weight.data_as<W>();
    for (int64_t t = 0; t < x.dim(0); ++t) {
      const auto offset = t * width;
      const float* row = input + offset;
      if (res) {
        for (int64_t i = 0; i < width; ++i) res[offset + i] += row[i];
        row = res + offset;
      }
      double sum = 0;
      for (int64_t i = 0; i < width; ++i) sum += double(row[i]) * row[i];
      const double inv = 1.0 / std::sqrt(sum / width + eps);
      for (int64_t i = 0; i < width; ++i) {
        output[offset + i] = static_cast<float>(row[i] * inv) * weight_value(weights[i]);
      }
    }
  });
  return {};
}

}  // namespace ignis
