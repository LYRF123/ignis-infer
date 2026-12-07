#pragma once

#include <vector>

#include "ignis/core/tensor_view.h"

namespace ignis {

struct BlockFp8Weight {
  TensorView q;          // Contiguous F8E4M3 [N, K].
  TensorView scale_inv;  // F32 [ceil(N / block_n), ceil(K / block_k)].
  int32_t block_n = 128, block_k = 128;
  int64_t out_features() const noexcept;
  int64_t in_features() const noexcept;
  double dequant(int64_t n, int64_t k) const;  // Requires a validated weight and in-range indices.
};

Status validate_block_fp8(const BlockFp8Weight& weight);
Status dequantize_block_fp8_rows(const BlockFp8Weight& weight, int64_t row_begin, int64_t row_end,
                                 const TensorView& out);

struct ScaledFp8Table {
  std::vector<TensorView> shards;  // Numeric shard order.
  int64_t rows_per_shard = 0, num_rows = 0, dim = 0;
  float scale = 1.f;
  // A table value is the BF16 rounding of the decoded byte multiplied by scale.
  Result<const uint8_t*> row_ptr(int64_t row) const;
};

}  // namespace ignis
