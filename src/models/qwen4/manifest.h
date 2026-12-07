#pragma once

#include <functional>

#include "ignis/models/qwen4_weights.h"

namespace ignis::detail {

struct Qwen4TensorSpec {
  std::string name;
  Shape shape;
  DType dtype;
  Qwen4ByteCategory category;
  std::span<const int64_t> i64_values;  // Expected PLE constants.
};

using Qwen4TensorVisitor = std::function<Status(const Qwen4TensorSpec&, TensorView&)>;

// Walks the checkpoint layout in model order and provides the destination views.
Status visit_qwen4_manifest(const Qwen4Config& cfg, Qwen4Weights& weights,
                            const Qwen4TensorVisitor& visit);

}  // namespace ignis::detail
