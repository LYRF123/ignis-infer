#pragma once

#include "backend/cpu_ref/thread_pool.h"
#include "ignis/backend/qwen4_ops.h"

namespace ignis {
class CpuRefBackend;
namespace detail {

class CpuRefQwen4Ops final : public Qwen4Ops {
 public:
  CpuRefQwen4Ops(CpuRefBackend& backend, ThreadPool& pool) : backend_(backend), pool_(pool) {}
  size_t workspace_bytes(int32_t max_tokens, int32_t max_seq_len) const noexcept override;
  Status hc_expand(const TensorView& e /*F32[T,H]*/, const TensorView& X /*F32[T,nH]*/) override;
  Status hc_pre(const TensorView& X, const TensorView& hc_norm, const TensorView& down,
                        const TensorView& up, const TensorView& inject, float eps, const TensorView& work,
                        const TensorView& x_in /*F32[T,H]*/, const TensorView& inj /*F32[T,n]*/) override;
  Status hc_post(const TensorView& f /*F32[T,H]*/, const TensorView& inj, const TensorView& X) override;
  Status ple_embed(const TensorView& ids, const AttentionMetadata& meta, const TensorView& slots,
                           const TensorView& ctx_state, int32_t eos, const TensorView& multipliers,
                           const TensorView& head_sizes, const TensorView& head_offsets,
                           const Fp8RowTableView& table, const TensorView& rows, const TensorView& emb) override;
  Status ple_gate_conv_add(const TensorView& key_raw, const TensorView& val, const TensorView& norm_key,
                                   const TensorView& norm_query, const TensorView& norm_conv,
                                   const TensorView& conv_w, int32_t dilation, float eps,
                                   const AttentionMetadata& meta, const TensorView& slots,
                                   const TensorView& conv_state, const TensorView& work, const TensorView& X) override;
  Status causal_conv_silu(const TensorView& x, const TensorView& w, int32_t dilation,
                                  const AttentionMetadata& meta, const TensorView& slots,
                                  const TensorView& state, const TensorView& out) override;
  Status gated_delta_rule(const TensorView& q, const TensorView& k, const TensorView& v,
                                  const TensorView& b, const TensorView& a, const TensorView& A_log,
                                  const TensorView& dt_bias, const AttentionMetadata& meta,
                                  const TensorView& slots, const TensorView& S, const TensorView& o) override;
  Status gated_rmsnorm(const TensorView& o, const TensorView& z, const TensorView& w, float eps,
                               Qwen4GateAct act, const TensorView& y) override;
  Status qsa_prepare(const TensorView& qg, const TensorView& k_raw, const TensorView& v,
                             const TensorView& q_norm, const TensorView& k_norm, float eps,
                             const TensorView& cos, const TensorView& sin, const AttentionMetadata& meta,
                             const TensorView& q_out, const TensorView& k_cache, const TensorView& v_cache) override;
  Status indexer_prepare(const TensorView& iqk, const TensorView& q_ln, const TensorView& k_ln,
                                 float eps, const TensorView& cos, const TensorView& sin,
                                 const AttentionMetadata& meta, const TensorView& slots,
                                 const TensorView& tail, const TensorView& iq, const TensorView& idx_cache) override;
  Status indexer_select(const TensorView& iq, const TensorView& idx_cache, const AttentionMetadata& meta,
                                int32_t budget, int32_t group, const TensorView& work,
                                const TensorView& sel, const TensorView& count) override;
  Status indexed_attention(const TensorView& q, const TensorView& k_cache, const TensorView& v_cache,
                                   const AttentionMetadata& meta, const TensorView& sel, const TensorView& count,
                                   float scale, const TensorView& gate, const TensorView& work,
                                   const TensorView& out) override;
  Status moe_route(const TensorView& logits /*F32[T,E]*/, int32_t top_k, bool renormalize,
                           const TensorView& ids /*I32[T,k]*/, const TensorView& weights /*F32[T,k]*/) override;
  size_t moe_workspace_bytes(int64_t tokens, int64_t hidden, int64_t intermediate,
                             int64_t experts, int64_t top_k) const noexcept override;
  Status moe_experts_fp8(const TensorView& x, const TensorView& ids, const TensorView& weights,
                                 std::span<const Fp8BlockWeightView> gate, std::span<const Fp8BlockWeightView> up,
                                 std::span<const Fp8BlockWeightView> down, const TensorView& shared_out,
                                 const TensorView& shared_gate_logit, const TensorView& work,
                                 const TensorView& y) override;

 private:
  CpuRefBackend& backend_;
  ThreadPool& pool_;
};

}  // namespace detail
}  // namespace ignis
