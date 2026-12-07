#include "models/quant/block_fp8.h"

#include <cmath>

#include "ignis/models/quant.h"

namespace ignis {
namespace {

bool dense_cpu_matrix(const TensorView& view, DType dtype) {
  return view.defined() && view.device() == Device::cpu() && view.dtype() == dtype &&
         view.rank() == 2 && view.is_contiguous();
}

}  // namespace

int64_t BlockFp8Weight::out_features() const noexcept { return q.dim(0); }
int64_t BlockFp8Weight::in_features() const noexcept { return q.dim(1); }

double BlockFp8Weight::dequant(int64_t n, int64_t k) const {
  const auto* q_values = static_cast<const uint8_t*>(q.data());
  const auto scale_index = (n / block_n) * scale_inv.dim(1) + k / block_k;
  return static_cast<double>(f8e4m3_bits_to_f32(q_values[n * in_features() + k])) *
         scale_inv.data_as<float>()[scale_index];
}

Status validate_block_fp8(const BlockFp8Weight& weight) {
  if (weight.block_n <= 0 || weight.block_k <= 0 || !dense_cpu_matrix(weight.q, DType::kF8E4M3) ||
      !dense_cpu_matrix(weight.scale_inv, DType::kF32)) {
    return invalid_argument("expected contiguous CPU FP8 weights and F32 block scales");
  }
  const auto n = weight.out_features();
  const auto k = weight.in_features();
  if (n <= 0 || k <= 0 || weight.scale_inv.dim(0) != detail::ceil_div(n, weight.block_n) ||
      weight.scale_inv.dim(1) != detail::ceil_div(k, weight.block_k)) {
    return invalid_argument("FP8 block scale grid does not match the weight shape");
  }
  const auto* scales = weight.scale_inv.data_as<float>();
  for (int64_t i = 0; i < weight.scale_inv.numel(); ++i) {
    if (!std::isfinite(scales[i]) || scales[i] <= 0.f) {
      return data_loss(str_cat("invalid FP8 scale at flat index ", i));
    }
  }
  return {};
}

Status dequantize_block_fp8_rows(const BlockFp8Weight& weight, int64_t row_begin, int64_t row_end,
                                 const TensorView& out) {
  IGNIS_RETURN_IF_ERROR(validate_block_fp8(weight));
  if (row_begin < 0 || row_end < row_begin || row_end > weight.out_features()) {
    return out_of_range("invalid FP8 dequantization row interval");
  }
  const auto k = weight.in_features();
  if (!dense_cpu_matrix(out, DType::kF32) || out.dim(0) != row_end - row_begin || out.dim(1) != k) {
    return invalid_argument("expected contiguous CPU F32 output matching the requested rows");
  }
  auto* output = out.data_as<float>();
  for (int64_t n = row_begin; n < row_end; ++n) {
    for (int64_t j = 0; j < k; ++j) *output++ = static_cast<float>(weight.dequant(n, j));
  }
  return {};
}

Result<const uint8_t*> ScaledFp8Table::row_ptr(int64_t row) const {
  if (row < 0 || row >= num_rows) return out_of_range(str_cat("PLE row ", row));
  if (rows_per_shard <= 0 || dim <= 0 ||
      static_cast<uint64_t>(row / rows_per_shard) >= shards.size()) {
    return failed_precondition("invalid PLE shard layout");
  }
  const auto& shard = shards[static_cast<size_t>(row / rows_per_shard)];
  if (!dense_cpu_matrix(shard, DType::kF8E4M3) || shard.dim(0) != rows_per_shard ||
      shard.dim(1) != dim) {
    return failed_precondition("invalid PLE shard view");
  }
  return static_cast<const uint8_t*>(shard.data()) + (row % rows_per_shard) * dim;
}

}  // namespace ignis
