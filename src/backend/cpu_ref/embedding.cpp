#include "ignis/backend/cpu_ref_backend.h"

#include "backend/cpu_ref/kernels.h"
#include "backend/cpu_ref/validate.h"

namespace ignis {

Status CpuRefBackend::embedding(const TensorView& ids, const TensorView& table,
                                const TensorView& out) {
  using namespace detail;
  if (!cpu_dense(ids, DType::kI32, 1) || !weight_rows(table) || table.dim(1) <= 0 ||
      !cpu_dense(out, DType::kF32, 2) || out.dim(0) != ids.dim(0) ||
      out.dim(1) != table.dim(1) || !disjoint(out, {&ids, &table})) {
    return invalid_argument("embedding layouts or aliasing");
  }
  const auto* input = ids.data_as<int32_t>();
  for (int64_t t = 0; t < ids.dim(0); ++t) {
    if (input[t] < 0 || input[t] >= table.dim(0)) return out_of_range("embedding index");
  }
  auto* output = out.data_as<float>();
  const auto width = table.dim(1);
  dispatch_weight(table.dtype(), [&]<class W> {
    const auto* rows = table.data_as<W>();
    for (int64_t t = 0; t < ids.dim(0); ++t) {
      for (int64_t i = 0; i < width; ++i) {
        output[t * width + i] = weight_value(rows[input[t] * table.stride(0) + i]);
      }
    }
  });
  return {};
}

}  // namespace ignis
