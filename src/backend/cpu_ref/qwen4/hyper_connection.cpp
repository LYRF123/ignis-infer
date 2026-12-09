#include "backend/cpu_ref/qwen4/qwen4_ops_cpu.h"

#include "backend/cpu_ref/qwen4/common.h"
#include "ignis/backend/cpu_ref_backend.h"

namespace ignis::detail {

Status CpuRefQwen4Ops::hc_expand(const TensorView& e, const TensorView& X) {
  if (!cpu_rows(e, DType::kF32) || !cpu_rows(X, DType::kF32) || e.dim(1) <= 0 ||
      X.dim(1) <= 0 || X.dim(1) % e.dim(1) || X.dim(0) != e.dim(0) || overlaps(X, e)) {
    return invalid_argument("invalid hyper-connection expansion");
  }
  const auto width = e.dim(1);
  for (int64_t t = 0; t < e.dim(0); ++t) {
    for (int64_t i = 0; i < X.dim(1); i += width) {
      std::copy_n(e.data_as<float>() + t * e.stride(0), width,
                  X.data_as<float>() + t * X.stride(0) + i);
    }
  }
  return {};
}

Status CpuRefQwen4Ops::hc_pre(const TensorView& X, const TensorView& norm, const TensorView& down,
                            const TensorView& up, const TensorView& inject, float eps,
                            const TensorView& work, const TensorView& x, const TensorView& inj) {
  if (!cpu_rows(X, DType::kF32) || !cpu_rows(x, DType::kF32) || x.dim(1) <= 0 ||
      !weight_dense(down, 2) || !weight_dense(up, 2) || !valid_eps(eps)) {
    return invalid_argument("invalid hyper-connection input");
  }
  const auto t = X.dim(0), width = X.dim(1), h = x.dim(1), r = down.dim(0), n = width / h;
  if (n <= 0 || width % h || !weight_vector(norm, width) || r <= 0 || down.dim(1) != width ||
      up.dim(0) != width || up.dim(1) != r || x.dim(0) != t ||
      width > (INT64_MAX - r) / 2 || (!f32_matrix(work, t, 2 * width + r) || !work.is_contiguous()) ||
      inject.defined() != inj.defined() ||
      (inject.defined() && (!weight_dense(inject, 2) || inject.dim(0) != n ||
                           inject.dim(1) != width || !f32_matrix(inj, t, n))) ||
      !disjoint(work, {&X, &norm, &down, &up, &inject, &x, &inj}) ||
      !disjoint(x, {&X, &norm, &down, &up, &inject, &inj}) ||
      !disjoint(inj, {&X, &norm, &down, &up, &inject})) {
    return invalid_argument("invalid hyper-connection shapes or aliasing");
  }
  auto* scratch = work.data_as<float>();
  auto xn = TensorView::make(scratch, DType::kF32, {t, width}).value();
  auto a = TensorView::make(t ? scratch + t * width : scratch, DType::kF32, {t, r}).value();
  auto m = TensorView::make(t ? scratch + t * (width + r) : scratch, DType::kF32, {t, width}).value();
  for (int64_t i = 0; i < t; ++i) {
    for (int64_t s = 0; s < n; ++s) {
      rmsnorm1p(X.data_as<float>() + i * X.stride(0) + s * h, norm, h, eps,
                xn.data_as<float>() + i * width + s * h, s * h);
    }
  }
  IGNIS_RETURN_IF_ERROR(backend_.gemm(xn, down, {}, a));
  for (int64_t i = 0; i < t; ++i) {
    for (int64_t j = 0; j < r; ++j) {
      auto& v = a.data_as<float>()[i * r + j];
      v = static_cast<float>(silu(double(v) / n));
    }
  }
  IGNIS_RETURN_IF_ERROR(backend_.gemm(a, up, {}, m));
  if (inj.defined()) IGNIS_RETURN_IF_ERROR(backend_.gemm(xn, inject, {}, inj));
  for (int64_t i = 0; i < t; ++i) {
    auto* mix = m.data_as<float>() + i * width;
    const auto* normalized = xn.data_as<float>() + i * width;
    for (int64_t j = 0; j < width; ++j) mix[j] = static_cast<float>(sigmoid(mix[j]));
    for (int64_t j = 0; j < h; ++j) {
      double sum = 0;
      for (int64_t s = 0; s < n; ++s) sum += double(mix[s * h + j]) * normalized[s * h + j];
      x.data_as<float>()[i * x.stride(0) + j] = static_cast<float>(sum / n);
    }
    if (inj.defined()) {
      for (int64_t s = 0; s < n; ++s) {
        auto& v = inj.data_as<float>()[i * inj.stride(0) + s];
        v = static_cast<float>(2 * sigmoid(double(v) / n));
      }
    }
  }
  return {};
}

Status CpuRefQwen4Ops::hc_post(const TensorView& f, const TensorView& inj, const TensorView& X) {
  if (!cpu_rows(f, DType::kF32) || !cpu_rows(inj, DType::kF32) || !cpu_rows(X, DType::kF32) ||
      f.dim(1) <= 0 || X.dim(1) <= 0 || X.dim(1) % f.dim(1) || X.dim(1) / f.dim(1) != inj.dim(1) ||
      f.dim(0) != X.dim(0) || inj.dim(0) != X.dim(0) || !disjoint(X, {&f, &inj})) {
    return invalid_argument("invalid hyper-connection residual");
  }
  for (int64_t t = 0; t < X.dim(0); ++t) {
    for (int64_t s = 0; s < inj.dim(1); ++s) {
      const double gate = inj.data_as<float>()[t * inj.stride(0) + s];
      auto* row = X.data_as<float>() + t * X.stride(0) + s * f.dim(1);
      const auto* value = f.data_as<float>() + t * f.stride(0);
      for (int64_t i = 0; i < f.dim(1); ++i) row[i] = static_cast<float>(double(row[i]) + gate * value[i]);
    }
  }
  return {};
}

}  // namespace ignis::detail
