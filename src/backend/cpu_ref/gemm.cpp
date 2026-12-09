#include "ignis/backend/cpu_ref_backend.h"

#include <algorithm>

#include "backend/cpu_ref/kernels.h"
#include "backend/cpu_ref/thread_pool.h"
#include "backend/cpu_ref/validate.h"

namespace ignis {
namespace {

template <class W, class B>
Status gemm_impl(detail::ThreadPool& pool, const TensorView& a, const TensorView& w,
                 const B* bias, const TensorView& out) {
  const auto* input = a.data_as<float>();
  const auto* weights = w.data_as<W>();
  auto* output = out.data_as<float>();
  const auto width = w.dim(1);
  constexpr int64_t kRows = 4, kColumns = 8;
  const auto tiles = w.dim(0) / kColumns + (w.dim(0) % kColumns != 0);
  return pool.parallel_for(tiles, [&](int64_t first, int64_t last) {
    for (int64_t tile = first; tile < last; ++tile) {
      const auto n = tile * kColumns;
      const auto cols = std::min(kColumns, w.dim(0) - n);
      for (int64_t m = 0; m < a.dim(0); m += kRows) {
        const auto rows = std::min(kRows, a.dim(0) - m);
        double sum[kRows][kColumns]{};
        for (int64_t k = 0; k < width; ++k) {
          double values[kColumns];
          for (int64_t j = 0; j < cols; ++j) {
            values[j] = detail::weight_value(weights[(n + j) * width + k]);
          }
          for (int64_t i = 0; i < rows; ++i) {
            const double x = input[(m + i) * a.stride(0) + k];
            for (int64_t j = 0; j < cols; ++j) sum[i][j] += x * values[j];
          }
        }
        for (int64_t i = 0; i < rows; ++i) {
          for (int64_t j = 0; j < cols; ++j) {
            if (bias) sum[i][j] += detail::weight_value(bias[n + j]);
            output[(m + i) * out.stride(0) + n + j] = static_cast<float>(sum[i][j]);
          }
        }
      }
    }
  });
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
  Status status;
  dispatch_weight(w.dtype(), [&]<class W> {
    if (bias.defined()) {
      dispatch_weight(bias.dtype(), [&]<class B> { status = gemm_impl<W>(*pool_, a, w, bias.data_as<B>(), out); });
    } else {
      status = gemm_impl<W>(*pool_, a, w, static_cast<const float*>(nullptr), out);
    }
  });
  return status;
}

}  // namespace ignis
