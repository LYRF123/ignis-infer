#pragma once

#include "ignis/backend/backend.h"

namespace ignis::detail {

Status validate_fp8_weight_view(const Fp8BlockWeightView& weight);
void gemm_block_fp8_range(const TensorView& a, const Fp8BlockWeightView& w,
                          const TensorView& out, int64_t first, int64_t last);

}  // namespace ignis::detail
