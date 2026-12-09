#pragma once

#include "ignis/backend/backend.h"

namespace ignis {
enum class Qwen4GateAct : uint8_t { kSigmoid, kSilu };

// 有状态 op 统一的约定：
// - meta 中的 query_start_loc、seq_lens 给出 ctx_b = seq_lens[b] − q_len_b；slots 为 I32 [B]。
// - 状态张量的第 0 维都是 slot。
// - 环形缓冲中，绝对时刻 τ 存在 τ mod depth 处：先读出全部所需历史，再写入本 batch 最后 min(depth, q_len) 个值。
// - op 只修改 slots 中列出的行。
class Qwen4Ops {
 public:
  virtual ~Qwen4Ops() = default;
  virtual size_t workspace_bytes(int32_t max_tokens, int32_t max_seq_len) const noexcept = 0;  // 包含每个线程的部分

  // 超连接 §2.3 ---------------------------------------------------------------
  virtual Status hc_expand(const TensorView& e /*F32[T,H]*/, const TensorView& X /*F32[T,nH]*/) = 0;
  // inject 为 !defined() 表示 final mixer，此时 inj 也必须为 !defined()。work: F32 [T, nH + R + nH]
  virtual Status hc_pre(const TensorView& X, const TensorView& hc_norm, const TensorView& down,
                        const TensorView& up, const TensorView& inject, float eps, const TensorView& work,
                        const TensorView& x_in /*F32[T,H]*/, const TensorView& inj /*F32[T,n]*/) = 0;
  virtual Status hc_post(const TensorView& f /*F32[T,H]*/, const TensorView& inj, const TensorView& X) = 0;

  // PLE §2.4 ------------------------------------------------------------------
  // 读写 ctx_state I32 [S, ngram−1]（reset 时为 EOS）；输出 rows I64 [T,16] 和 emb F32 [T,2048]
  virtual Status ple_embed(const TensorView& ids, const AttentionMetadata& meta, const TensorView& slots,
                           const TensorView& ctx_state, int32_t eos, const TensorView& multipliers,
                           const TensorView& head_sizes, const TensorView& head_offsets,
                           const Fp8RowTableView& table, const TensorView& rows, const TensorView& emb) = 0;
  // key_raw = W_key·e [T,nH]，val [T,H]；把 PLE 结果原地加到 X 上；conv_state F32 [S, 9, nH]（环形）
  virtual Status ple_gate_conv_add(const TensorView& key_raw, const TensorView& val, const TensorView& norm_key,
                                   const TensorView& norm_query, const TensorView& norm_conv,
                                   const TensorView& conv_w, int32_t dilation, float eps,
                                   const AttentionMetadata& meta, const TensorView& slots,
                                   const TensorView& conv_state, const TensorView& work, const TensorView& X) = 0;

  // 通用的因果深度卷积加 SiLU（DeltaNet：d=1，depth=3）--------------------------------
  // x F32 [T,C]（卷积前）；w {BF16,F32} [C,1,K]；state F32 [S, (K−1)·d, C]；out F32 [T,C] = silu(conv)
  virtual Status causal_conv_silu(const TensorView& x, const TensorView& w, int32_t dilation,
                                  const AttentionMetadata& meta, const TensorView& slots,
                                  const TensorView& state, const TensorView& out) = 0;

  // DeltaNet §2.5 -------------------------------------------------------------
  // q,k 为 [T,Hk,Dk] 的跨步视图（l2 归一化之前）；v [T,Hv,Dv]；b,a F32 [T,Hv]；S F32 [S,Hv,Dk,Dv]；o F32 [T,Hv,Dv]
  virtual Status gated_delta_rule(const TensorView& q, const TensorView& k, const TensorView& v,
                                  const TensorView& b, const TensorView& a, const TensorView& A_log,
                                  const TensorView& dt_bias, const AttentionMetadata& meta,
                                  const TensorView& slots, const TensorView& S, const TensorView& o) = 0;
  virtual Status gated_rmsnorm(const TensorView& o, const TensorView& z, const TensorView& w, float eps,
                               Qwen4GateAct act, const TensorView& y) = 0;

  // QSA §2.6 ------------------------------------------------------------------
  // Each workspace is a CPU U8 buffer aligned for double.
  // qg F32 [T, Hq·2D]（按 head 交错）；k_raw/v F32 [T, Hkv·D]；cos/sin F32 [max_pos, r/2]；
  // 把归一化并旋转后的 k 和原始 v 写到 slot_mapping 指定位置；q_out F32 [T,Hq,D]
  virtual Status qsa_prepare(const TensorView& qg, const TensorView& k_raw, const TensorView& v,
                             const TensorView& q_norm, const TensorView& k_norm, float eps,
                             const TensorView& cos, const TensorView& sin, const AttentionMetadata& meta,
                             const TensorView& q_out, const TensorView& k_cache, const TensorView& v_cache) = 0;
  // iqk F32 [T,(ni+1)·Di]；输出 iq F32 [T,ni,Di]；tail F32 [S, G, Di]（环形）；
  // idx_cache F32 [NB, BS/G, Di]：本 batch 内完整的每个组 j 写入一次
  virtual Status indexer_prepare(const TensorView& iqk, const TensorView& q_ln, const TensorView& k_ln,
                                 float eps, const TensorView& cos, const TensorView& sin,
                                 const AttentionMetadata& meta, const TensorView& slots,
                                 const TensorView& tail, const TensorView& iq, const TensorView& idx_cache) = 0;
  // sel I32 [T, B + G − 1]（token 位置升序，不足补 −1）；count I32 [T]
  virtual Status indexer_select(const TensorView& iq, const TensorView& idx_cache, const AttentionMetadata& meta,
                                int32_t budget, int32_t group, const TensorView& work,
                                const TensorView& sel, const TensorView& count) = 0;
  // out F32 [T, Hq·D] = (Σ_{p∈sel} softmax_double(q·k_p·scale)·v_p) ⊙ σ(gate)；gate 是 qg 的跨步视图
  virtual Status indexed_attention(const TensorView& q, const TensorView& k_cache, const TensorView& v_cache,
                                   const AttentionMetadata& meta, const TensorView& sel, const TensorView& count,
                                   float scale, const TensorView& gate, const TensorView& work,
                                   const TensorView& out) = 0;

  // MoE §2.7 ------------------------------------------------------------------
  virtual Status moe_route(const TensorView& logits /*F32[T,E]*/, int32_t top_k, bool renormalize,
                           const TensorView& ids /*I32[T,k]*/, const TensorView& weights /*F32[T,k]*/) = 0;
  // Expert grouping and routed outputs use a CPU U8 buffer aligned for float.
  virtual size_t moe_workspace_bytes(int64_t tokens, int64_t hidden, int64_t intermediate,
                                     int64_t experts, int64_t top_k) const noexcept = 0;
  virtual Status moe_experts_fp8(const TensorView& x, const TensorView& ids, const TensorView& weights,
                                 std::span<const Fp8BlockWeightView> gate, std::span<const Fp8BlockWeightView> up,
                                 std::span<const Fp8BlockWeightView> down, const TensorView& shared_out,
                                 const TensorView& shared_gate_logit, const TensorView& work,
                                 const TensorView& y) = 0;
};
}  // namespace ignis
