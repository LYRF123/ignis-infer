#include "backend/cpu_ref/gemm_block_fp8.h"

#include <algorithm>
#include <array>
#include <cmath>

#include "backend/cpu_ref/thread_pool.h"
#include "backend/cpu_ref/validate.h"
#include "ignis/backend/cpu_ref_backend.h"

namespace ignis::detail {
namespace {

const auto kFp8Values = [] {
  std::array<double, 256> values{};
  for (size_t i = 0; i < values.size(); ++i) values[i] = f8e4m3_bits_to_f32(i);
  return values;
}();

int64_t ceil_div(int64_t n, int64_t d) { return n / d + (n % d != 0); }

}  // namespace

Status validate_fp8_weight_view(const Fp8BlockWeightView& w) {
  if (!cpu_dense(w.q, DType::kF8E4M3, 2) || !cpu_dense(w.scale_inv, DType::kF32, 2) ||
      w.block_n <= 0 || w.block_k <= 0 || w.q.dim(0) <= 0 || w.q.dim(1) <= 0 ||
      w.scale_inv.dim(0) != ceil_div(w.q.dim(0), w.block_n) ||
      w.scale_inv.dim(1) != ceil_div(w.q.dim(1), w.block_k)) {
    return invalid_argument("invalid block FP8 weight or scale layout");
  }
  const auto* scales = w.scale_inv.data_as<float>();
  for (int64_t i = 0; i < w.scale_inv.numel(); ++i) {
    if (!std::isfinite(scales[i]) || scales[i] <= 0) return data_loss("invalid FP8 GEMM scale");
  }
  return {};
}

void gemm_block_fp8_range(const TensorView& a, const Fp8BlockWeightView& w,
                          const TensorView& out, int64_t first, int64_t last) {
  const auto* q = static_cast<const uint8_t*>(w.q.data());
  const auto* scales = w.scale_inv.data_as<float>();
  const auto width = a.dim(1);
  const auto* input = a.data_as<float>();
  auto* dst = out.data_as<float>();
  constexpr int64_t kRows = 8, kDecode = 128;
  for (int64_t n = first; n < last; ++n) {
    const auto* row = q + n * width;
    const auto* scale = scales + (n / w.block_n) * w.scale_inv.dim(1);
    for (int64_t m = 0; m < a.dim(0); m += kRows) {
      const auto rows = std::min(kRows, a.dim(0) - m);
      double sum[kRows]{};
      for (int64_t begin = 0; begin < width;) {
        const auto count = std::min({kDecode, int64_t{w.block_k} - begin % w.block_k, width - begin});
        const double s = scale[begin / w.block_k];
        double decoded[kDecode];
        for (int64_t k = 0; k < count; ++k) decoded[k] = kFp8Values[row[begin + k]] * s;
        for (int64_t i = 0; i < rows; ++i) {
          const auto* values = input + (m + i) * a.stride(0) + begin;
          for (int64_t k = 0; k < count; ++k) sum[i] += double(values[k]) * decoded[k];
        }
        begin += count;
      }
      for (int64_t i = 0; i < rows; ++i) dst[(m + i) * out.stride(0) + n] = static_cast<float>(sum[i]);
    }
  }
}

}  // namespace ignis::detail

namespace ignis {

Status CpuRefBackend::gemm_block_fp8(const TensorView& a, const Fp8BlockWeightView& w,
                                    const TensorView& out) {
  using namespace detail;
  IGNIS_RETURN_IF_ERROR(validate_fp8_weight_view(w));
  if (!cpu_rows(a, DType::kF32) || !cpu_rows(out, DType::kF32) || a.dim(1) != w.q.dim(1) ||
      out.dim(0) != a.dim(0) || out.dim(1) != w.q.dim(0) || !disjoint(out, {&a, &w.q, &w.scale_inv})) {
    return invalid_argument("block FP8 GEMM layout or aliasing");
  }
  return pool_->parallel_for(w.q.dim(0), [&](int64_t first, int64_t last) {
    gemm_block_fp8_range(a, w, out, first, last);
  });
}

}  // namespace ignis
