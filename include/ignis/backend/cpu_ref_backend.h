#pragma once

#include <memory>
#include "ignis/backend/backend.h"

namespace ignis {

class CpuRefBackend final : public Backend {
 public:
  std::string_view name() const noexcept override;
  Device device() const noexcept override;
  Status embedding(const TensorView& ids, const TensorView& table, const TensorView& out) override;
  Status rmsnorm_residual(const TensorView& x, const TensorView& residual,
                                  const TensorView& weight, float eps, const TensorView& out) override;
  Status qk_norm_rope_kv_write(const TensorView& qkv, const TensorView& q_norm_w,
                                       const TensorView& k_norm_w, float norm_eps,
                                       const TensorView& rope_cos, const TensorView& rope_sin,
                                       const AttentionMetadata& meta, const TensorView& q_out,
                                       const TensorView& k_cache, const TensorView& v_cache) override;
  size_t attention_workspace_bytes(int32_t max_seq_len, int32_t num_q_heads) const noexcept override;
  Status attention(const TensorView& q, const TensorView& k_cache, const TensorView& v_cache,
                           const AttentionMetadata& meta, float scale, const TensorView& workspace,
                           const TensorView& out) override;
  Status gemm(const TensorView& a, const TensorView& w, const TensorView& bias,
                      const TensorView& out) override;
  Status silu_mul(const TensorView& x, const TensorView& out) override;
  size_t sample_workspace_bytes(int32_t batch, int64_t vocab) const noexcept override;
  Status sample(const TensorView& logits, std::span<const SamplingParams> params,
                        std::span<const uint64_t> steps, const TensorView& workspace,
                        const TensorView& out_ids) override;
};

std::unique_ptr<Backend> make_cpu_ref_backend();

}  // namespace ignis
