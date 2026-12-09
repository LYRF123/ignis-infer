#include "backend/cpu_ref/qwen4/qwen4_ops_cpu.h"

#include "backend/cpu_ref/gemm_block_fp8.h"
#include "backend/cpu_ref/qwen4/common.h"

namespace ignis::detail {

Status CpuRefQwen4Ops::moe_route(const TensorView& logits, int32_t top_k, bool renormalize,
                               const TensorView& ids, const TensorView& weights) {
  if (!cpu_rows(logits, DType::kF32) || logits.dim(1) > INT32_MAX ||
      !cpu_rows(ids, DType::kI32) || top_k <= 0 || top_k > logits.dim(1) ||
      ids.dim(0) != logits.dim(0) || ids.dim(1) != top_k ||
      !f32_matrix(weights, logits.dim(0), top_k) ||
      !disjoint(ids, {&logits, &weights}) || !disjoint(weights, {&logits})) {
    return invalid_argument("invalid MoE routing buffers");
  }
  for (int64_t t = 0; t < logits.dim(0); ++t) {
    const auto* row = logits.data_as<float>() + t * logits.stride(0);
    for (int64_t e = 0; e < logits.dim(1); ++e) {
      if (!std::isfinite(row[e])) return data_loss("non-finite router logit");
    }
  }
  return pool_.parallel_for(logits.dim(0), [&](int64_t first, int64_t last) {
    for (auto t = first; t < last; ++t) {
      const auto* row = logits.data_as<float>() + t * logits.stride(0);
      auto* selected = ids.data_as<int32_t>() + t * ids.stride(0);
      auto* probs = weights.data_as<float>() + t * weights.stride(0);
      int32_t count = 0;
      for (int32_t expert = 0; expert < logits.dim(1); ++expert) {
        auto j = count;
        while (j > 0 && row[expert] > row[selected[j - 1]]) {
          if (j < top_k) selected[j] = selected[j - 1];
          --j;
        }
        if (j < top_k) selected[j] = expert;
        if (count < top_k) ++count;
      }
      const double max_logit = row[selected[0]];
      double denom = 0;
      for (int64_t e = 0; e < logits.dim(1); ++e) denom += std::exp(double(row[e]) - max_logit);
      double selected_sum = 1;
      if (renormalize) {
        selected_sum = 0;
        for (int32_t j = 0; j < top_k; ++j) {
          selected_sum += std::exp(double(row[selected[j]]) - max_logit) / denom;
        }
      }
      for (int32_t j = 0; j < top_k; ++j) {
        const double p = std::exp(double(row[selected[j]]) - max_logit) / denom;
        probs[j] = static_cast<float>(p / selected_sum);
      }
    }
  });
}

namespace {

constexpr int64_t kExpertTile = 8;

struct ExpertWorkspace {
  size_t routes = 0;
  size_t lane_width = 0;
  size_t bytes = 0;
};

ExpertWorkspace expert_workspace(int64_t t, int64_t h, int64_t i, int64_t e, int64_t k,
                                 int32_t workers) {
  ExpertWorkspace plan;
  const auto invalid = ExpertWorkspace{0, 0, SIZE_MAX};
  if (t <= 0 || h <= 0 || i <= 0 || e <= 0 || k <= 0 || t > INT32_MAX / k || e > INT32_MAX) {
    return invalid;
  }
  plan.routes = static_cast<size_t>(t * k);
  const auto tile = static_cast<size_t>(std::min(kExpertTile, t));
  size_t result, communication, intermediate, lane_storage, total;
  if (__builtin_mul_overflow(plan.routes, h, &result) ||
      __builtin_mul_overflow(static_cast<size_t>(e), size_t{2}, &communication) ||
      __builtin_add_overflow(communication, 1 + 2 * plan.routes, &communication) ||
      __builtin_mul_overflow(static_cast<size_t>(i), size_t{3}, &intermediate) ||
      __builtin_add_overflow(intermediate, h, &plan.lane_width) ||
      __builtin_mul_overflow(plan.lane_width, tile, &plan.lane_width) ||
      __builtin_mul_overflow(plan.lane_width, workers, &lane_storage) ||
      __builtin_add_overflow(result, communication, &total) ||
      __builtin_add_overflow(total, lane_storage, &total) ||
      __builtin_mul_overflow(total, sizeof(float), &plan.bytes)) return invalid;
  return plan;
}

}  // namespace

size_t CpuRefQwen4Ops::moe_workspace_bytes(int64_t tokens, int64_t hidden, int64_t intermediate,
    int64_t experts, int64_t top_k) const noexcept {
  return expert_workspace(tokens, hidden, intermediate, experts, top_k, pool_.size()).bytes;
}

Status CpuRefQwen4Ops::moe_experts_fp8(const TensorView& x, const TensorView& ids,
    const TensorView& weights, std::span<const Fp8BlockWeightView> gate,
    std::span<const Fp8BlockWeightView> up, std::span<const Fp8BlockWeightView> down,
    const TensorView& shared, const TensorView& shared_gate, const TensorView& work, const TensorView& y) {
  if (!cpu_rows(x, DType::kF32) || !cpu_rows(ids, DType::kI32) || x.dim(0) <= 0 || x.dim(1) <= 0 ||
      ids.dim(0) != x.dim(0) || ids.dim(1) <= 0 || ids.dim(1) > static_cast<int64_t>(gate.size()) ||
      gate.empty() || gate.size() > INT32_MAX || gate.size() != up.size() || gate.size() != down.size() ||
      !f32_matrix(weights, ids.dim(0), ids.dim(1)) || !f32_matrix(y, x.dim(0), x.dim(1)) ||
      !f32_matrix(shared, x.dim(0), x.dim(1)) || !f32_matrix(shared_gate, x.dim(0), 1) ||
      !disjoint(y, {&x, &ids, &weights, &shared, &shared_gate, &work}) ||
      !disjoint(work, {&x, &ids, &weights, &shared, &shared_gate})) {
    return invalid_argument("invalid MoE expert layouts");
  }
  const auto tokens = x.dim(0), hidden = x.dim(1);
  if (!cpu_dense(gate[0].q, DType::kF8E4M3, 2)) return invalid_argument("invalid expert gate");
  const auto intermediate = gate[0].q.dim(0);
  for (size_t e = 0; e < gate.size(); ++e) {
    for (const auto* w : {&gate[e], &up[e], &down[e]}) {
      IGNIS_RETURN_IF_ERROR(validate_fp8_weight_view(*w));
      const auto n = w == &down[e] ? hidden : intermediate;
      const auto k = w == &down[e] ? intermediate : hidden;
      if (w->q.dim(0) != n || w->q.dim(1) != k ||
          !disjoint(y, {&w->q, &w->scale_inv}) || !disjoint(work, {&w->q, &w->scale_inv})) {
        return invalid_argument("invalid expert shape or aliasing");
      }
    }
  }
  const auto experts = static_cast<int32_t>(gate.size());
  const auto top_k = ids.dim(1);
  const auto workers = pool_.size();
  const auto plan = expert_workspace(tokens, hidden, intermediate, experts, top_k, workers);
  if (plan.bytes == SIZE_MAX || work.dtype() != DType::kU8 ||
      !workspace_valid(work, plan.bytes, alignof(float))) {
    return invalid_argument("short MoE expert workspace");
  }
  for (int64_t t = 0; t < tokens; ++t) {
    const auto* selected = ids.data_as<int32_t>() + t * ids.stride(0);
    for (int64_t j = 0; j < ids.dim(1); ++j) {
      if (selected[j] < 0 || static_cast<size_t>(selected[j]) >= gate.size() ||
          std::find(selected, selected + j, selected[j]) != selected + j) {
        return invalid_argument("invalid or duplicate routed expert");
      }
    }
  }

  auto* expert_offsets = static_cast<int32_t*>(work.data());
  auto* ends = expert_offsets + experts + 1;
  auto* routes = ends + experts;
  auto* row_for_route = routes + plan.routes;
  auto* results = reinterpret_cast<float*>(row_for_route + plan.routes);
  auto* lanes = results + plan.routes * hidden;
  std::fill_n(expert_offsets, static_cast<size_t>(experts) + 1, 0);
  for (int64_t t = 0; t < tokens; ++t) {
    const auto* selected = ids.data_as<int32_t>() + t * ids.stride(0);
    for (int64_t j = 0; j < top_k; ++j) ++expert_offsets[selected[j] + 1];
  }
  for (int32_t e = 0; e < experts; ++e) {
    expert_offsets[e + 1] += expert_offsets[e];
    ends[e] = expert_offsets[e];
  }
  for (int64_t t = 0; t < tokens; ++t) {
    const auto* selected = ids.data_as<int32_t>() + t * ids.stride(0);
    for (int32_t j = 0; j < top_k; ++j) {
      routes[ends[selected[j]]++] = static_cast<int32_t>(t * top_k + j);
    }
  }

  const auto tile_size = std::min(kExpertTile, tokens);
  IGNIS_RETURN_IF_ERROR(pool_.parallel_for(workers, [&](int64_t first, int64_t last) {
    for (auto lane = first; lane < last; ++lane) {
      auto* input = lanes + lane * plan.lane_width;
      auto* gate_buf = input + tile_size * hidden;
      auto* up_buf = gate_buf + tile_size * intermediate;
      auto* act_buf = up_buf + tile_size * intermediate;
      for (auto e = lane; e < experts; e += workers) {
        const int64_t end = expert_offsets[e + 1];
        for (int64_t begin = expert_offsets[e]; begin < end; begin += tile_size) {
          const auto count = std::min(tile_size, end - begin);
          // The expert owns this bucket's rows, so no worker can write to
          // another worker's slots in the shared results array.
          for (int64_t j = 0; j < count; ++j) {
            const auto token = routes[begin + j] / top_k;
            std::copy_n(x.data_as<float>() + token * x.stride(0), hidden, input + j * hidden);
          }
          const auto a = TensorView::make(input, DType::kF32, {count, hidden}).value();
          const auto g = TensorView::make(gate_buf, DType::kF32, {count, intermediate}).value();
          const auto u = TensorView::make(up_buf, DType::kF32, {count, intermediate}).value();
          const auto act = TensorView::make(act_buf, DType::kF32, {count, intermediate}).value();
          const auto result = TensorView::make(results + begin * hidden, DType::kF32, {count, hidden}).value();
          gemm_block_fp8_range(a, gate[e], g, 0, intermediate);
          gemm_block_fp8_range(a, up[e], u, 0, intermediate);
          for (int64_t i = 0; i < g.numel(); ++i) act_buf[i] = static_cast<float>(silu(gate_buf[i]) * up_buf[i]);
          gemm_block_fp8_range(act, down[e], result, 0, hidden);
        }
      }
    }
  }));

  // Map each (token, router rank) to its routed result, reusing the bucket
  // storage now that all expert jobs have finished.
  for (size_t row = 0; row < plan.routes; ++row) row_for_route[routes[row]] = static_cast<int32_t>(row);
  return pool_.parallel_for(tokens, [&](int64_t first, int64_t last) {
    for (auto t = first; t < last; ++t) {
      const auto* selected = ids.data_as<int32_t>() + t * ids.stride(0);
      auto* order = routes + t * top_k;
      for (int32_t j = 0; j < top_k; ++j) order[j] = j;
      std::sort(order, order + top_k, [selected](int32_t a, int32_t b) { return selected[a] < selected[b]; });
      const auto* probabilities = weights.data_as<float>() + t * weights.stride(0);
      const auto* shared_row = shared.data_as<float>() + t * shared.stride(0);
      const auto gate_value = sigmoid(shared_gate.data_as<float>()[t * shared_gate.stride(0)]);
      auto* dst = y.data_as<float>() + t * y.stride(0);
      for (int64_t j = 0; j < hidden; ++j) {
        double sum = 0;
        for (int64_t i = 0; i < top_k; ++i) {
          const auto rank = order[i];
          const auto row = row_for_route[t * top_k + rank];
          sum += double(probabilities[rank]) * results[row * hidden + j];
        }
        dst[j] = static_cast<float>(sum + gate_value * shared_row[j]);
      }
    }
  });
}

}  // namespace ignis::detail
