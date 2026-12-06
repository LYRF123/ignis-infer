#include "ignis/backend/cpu_ref_backend.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "backend/cpu_ref/validate.h"

namespace ignis {

size_t CpuRefBackend::sample_workspace_bytes(int32_t, int64_t vocab) const noexcept {
  return vocab > 0 && vocab <= INT32_MAX ? static_cast<size_t>(vocab) * sizeof(int32_t) : 0;
}

Status CpuRefBackend::sample(const TensorView& logits, std::span<const SamplingParams> params,
                             std::span<const uint64_t> steps, const TensorView& workspace,
                             const TensorView& out) {
  using namespace detail;
  if (!cpu_rows(logits, DType::kF32) || !cpu_dense(out, DType::kI32, 1) ||
      logits.dim(0) != out.dim(0) || logits.dim(0) > INT32_MAX ||
      params.size() != static_cast<size_t>(out.dim(0)) || steps.size() != params.size() ||
      logits.dim(1) <= 0 || logits.dim(1) > INT32_MAX) {
    return invalid_argument("sampling layouts");
  }
  const auto batch = static_cast<int32_t>(logits.dim(0));
  const auto vocab = static_cast<int32_t>(logits.dim(1));
  const auto byte_view = [](auto span) {
    const auto bytes = std::as_bytes(span);
    return TensorView::make(const_cast<std::byte*>(bytes.data()), DType::kU8,
                           {static_cast<int64_t>(bytes.size())});
  };
  IGNIS_ASSIGN_OR_RETURN(auto params_bytes, byte_view(params));
  IGNIS_ASSIGN_OR_RETURN(auto step_bytes, byte_view(steps));
  if (!workspace_valid(workspace, sample_workspace_bytes(batch, vocab), alignof(int32_t)) ||
      !disjoint(out, {&logits, &workspace, &params_bytes, &step_bytes}) ||
      !disjoint(workspace, {&logits, &params_bytes, &step_bytes})) {
    return invalid_argument("sampling workspace or aliasing");
  }
  const auto* data = logits.data_as<float>();
  auto* ids = out.data_as<int32_t>();
  auto* indices = static_cast<int32_t*>(workspace.data());
  for (int32_t b = 0; b < batch; ++b) {
    const auto& options = params[b];
    if (!std::isfinite(options.temperature) || options.temperature < 0 || options.top_k < 0 ||
        !(options.top_p > 0 && options.top_p <= 1)) {
      return invalid_argument("invalid sampling parameters");
    }
    const auto* row = data + b * logits.stride(0);
    for (int32_t i = 0; i < vocab; ++i) {
      if (!std::isfinite(row[i])) return data_loss("non-finite logit");
    }
  }
  for (int32_t b = 0; b < batch; ++b) {
    const auto& options = params[b];
    const auto* row = data + b * logits.stride(0);
    if (options.temperature == 0 || options.top_k == 1) {
      ids[b] = static_cast<int32_t>(std::max_element(row, row + vocab) - row);
      continue;
    }
    std::iota(indices, indices + vocab, 0);
    std::sort(indices, indices + vocab, [&](int32_t a, int32_t c) {
      return row[a] == row[c] ? a < c : row[a] > row[c];
    });
    int32_t count = options.top_k ? std::min(options.top_k, vocab) : vocab;
    const double maximum = row[indices[0]];
    const auto weight = [&](int32_t index) {
      return std::exp((row[indices[index]] - maximum) / options.temperature);
    };
    double total = 0;
    for (int32_t i = 0; i < count; ++i) total += weight(i);
    if (options.top_p < 1) {
      double prefix = 0;
      int32_t keep = 0;
      do {
        prefix += weight(keep++);
      } while (keep < count && prefix / total < options.top_p);
      count = keep;
      total = prefix;
    }
    const double target = sampling_uniform(options.seed, steps[b]) * total;
    double cumulative = 0;
    ids[b] = indices[count - 1];
    for (int32_t i = 0; i < count; ++i) {
      cumulative += weight(i);
      if (cumulative > target) {
        ids[b] = indices[i];
        break;
      }
    }
  }
  return {};
}

}  // namespace ignis
