#include "ignis/backend/cpu_ref_backend.h"

#include "backend/cpu_ref/kernels.h"
#include "backend/cpu_ref/validate.h"

namespace ignis {
namespace {

template <class W, class B>
void gemm_impl(const TensorView& a, const TensorView& w, const B* bias, const TensorView& out) {
  const auto* input = a.data_as<float>();
  const auto* weights = w.data_as<W>();
  auto* output = out.data_as<float>();
  const auto width = w.dim(1);
  for (int64_t m = 0; m < a.dim(0); ++m) {
    const auto* row = input + m * a.stride(0);
    for (int64_t n = 0; n < w.dim(0); ++n) {
      const auto* weight = weights + n * width;
      double sum = 0;
      for (int64_t k = 0; k < width; ++k) sum += double(row[k]) * detail::weight_value(weight[k]);
      if (bias) sum += detail::weight_value(bias[n]);
      output[m * out.stride(0) + n] = static_cast<float>(sum);
    }
  }
}

}  // namespace

Status CpuRefBackend::gemm(const TensorView& a, const TensorView& w, const TensorView& bias,
                           const TensorView& out) {
  using namespace detail;
  if (!cpu_rows(a, DType::kF32) || !weight_dense(w, 2) || !cpu_rows(out, DType::kF32) ||
      a.dim(1) != w.dim(1) || a.dim(1) <= 0 || out.dim(0) != a.dim(0) || out.dim(1) != w.dim(0) ||
      (bias.defined() && (!weight_dense(bias, 1) || bias.dim(0) != w.dim(0))) ||
      !disjoint(out, {&a, &w, &bias})) {
    return invalid_argument("gemm layouts or aliasing");
  }
  dispatch_weight(w.dtype(), [&]<class W> {
    if (bias.defined()) {
      dispatch_weight(bias.dtype(), [&]<class B> { gemm_impl<W>(a, w, bias.data_as<B>(), out); });
    } else {
      gemm_impl<W>(a, w, static_cast<const float*>(nullptr), out);
    }
  });
  return {};
}

}  // namespace ignis
