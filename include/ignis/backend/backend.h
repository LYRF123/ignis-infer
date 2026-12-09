#pragma once

#include <span>
#include "ignis/backend/attention_metadata.h"
#include "ignis/backend/sampling.h"

namespace ignis {

struct Fp8BlockWeightView {
  TensorView q, scale_inv;
  int32_t block_n = 128, block_k = 128;
};

struct Fp8RowTableView {
  std::span<const TensorView> shards;
  int64_t rows_per_shard = 0, num_rows = 0, dim = 0;
  float scale = 1.f;
};

class Qwen4Ops;

// backend.h — every op validates device/dtype/shape/strides/aliasing and returns kInvalidArgument
// (or the code listed). No op allocates. "row-strided" = rank-2, stride(1)==1, stride(0)>=dim(1).
class Backend {
 public:
  virtual ~Backend() = default;
  virtual std::string_view name() const noexcept = 0;
  virtual Device device() const noexcept = 0;

  // ids I32 [T]; table {F32,BF16,F16} [V,H] row-strided; out F32 [T,H] contiguous.
  // out[t,:] = float(table[ids[t],:]). id<0||id>=V → kOutOfRange. (Also used as F32 row-gather.)
  virtual Status embedding(const TensorView& ids, const TensorView& table, const TensorView& out) = 0;

  // x F32 [T,H] contiguous; residual F32 [T,H] contiguous or !defined(); weight {F32,BF16,F16} [H];
  // out F32 [T,H]. If residual defined: residual[t,i] = residual[t,i] + x[t,i] (fp32, in place), r = residual;
  // else r = x. inv = 1.0 / std::sqrt(mean_i(double(r)^2) + double(eps));
  // out[t,i] = float(double(r[t,i]) * inv) * float(w[i])   (final multiply in fp32, as HF).
  // Aliasing: out may == x; out must not overlap residual/weight; residual must not overlap x.
  virtual Status rmsnorm_residual(const TensorView& x, const TensorView& residual,
                                  const TensorView& weight, float eps, const TensorView& out) = 0;

  // qkv F32 [T,(Hq+2Hkv)*D] row-strided, per row [q | k | v]. q_norm_w/k_norm_w {F32,BF16,F16} [D],
  // both defined (Qwen3) or both !defined(). rope_cos/rope_sin F32 [max_pos, D/2] contiguous.
  // q_out F32 [T,Hq,D] contiguous; k_cache/v_cache F32 [NB,BS,Hkv,D] contiguous.
  // Per token t, per head: (1) if norm: per-head RMSNorm over D (same formula as above, eps=norm_eps);
  // (2) RoPE rotate_half (NeoX): for i<D/2, c=cos[pos,i], s=sin[pos,i], x0=x[i], x1=x[i+D/2]:
  //     y[i] = x0*c + (-x1)*s ;  y[i+D/2] = x1*c + x0*s   (fp32, no FMA)
  // (3) q→q_out[t]; k(normed+roped), v(raw) → cache[slot/BS][slot%BS] unless slot==-1.
  // pos∉[0,max_pos) → kOutOfRange; slot ≥ NB*BS → kOutOfRange. Hq, Hkv, D derived from shapes.
  virtual Status qk_norm_rope_kv_write(const TensorView& qkv, const TensorView& q_norm_w,
                                       const TensorView& k_norm_w, float norm_eps,
                                       const TensorView& rope_cos, const TensorView& rope_sin,
                                       const AttentionMetadata& meta, const TensorView& q_out,
                                       const TensorView& k_cache, const TensorView& v_cache) = 0;

  // Paged causal GQA. q F32 [T,Hq,D]; out F32 [T,Hq,D] contiguous, must not overlap q.
  // Token j of seq b (ctx_b = seq_lens[b]-q_len_b) attends kv positions p ∈ [0, ctx_b + j] inclusive.
  // kv_head = h / (Hq/Hkv). s_p = dot_f64(q,k_p) * double(scale); m = max s_p;
  // out = Σ exp(s_p-m) v_p / Σ exp(s_p-m), all double, p ascending, rounded once to float.
  // Validates: Hq % Hkv == 0; positions/slot_mapping consistent with seq_lens/block_tables;
  // ceil(seq_len/BS) <= block_tables.dim(1); block ids in [0,NB).
  // When kv_slot_state is provided, attended slots must be readable after RoPE writes.
  virtual size_t attention_workspace_bytes(int32_t max_seq_len, int32_t num_q_heads) const noexcept = 0;
  virtual Status attention(const TensorView& q, const TensorView& k_cache, const TensorView& v_cache,
                           const AttentionMetadata& meta, float scale, const TensorView& workspace,
                           const TensorView& out) = 0;

  // a F32 [M,K] row-strided; w {F32,BF16,F16} [N,K] contiguous (HF Linear layout);
  // bias {F32,BF16,F16} [N] or !defined(); out F32 [M,N] row-strided, must not overlap a/w.
  // out[m,n] = float( Σ_{k ascending} double(a[m,k])*double(w[n,k]) + double(bias[n]) ).
  virtual Status gemm(const TensorView& a, const TensorView& w, const TensorView& bias,
                      const TensorView& out) = 0;

  // x F32 [T,2I] row-strided = [gate | up]; out F32 [T,I] contiguous, must not overlap x.
  // out[t,i] = float( g/(1+exp(-g)) * u ) with g,u as double.
  virtual Status silu_mul(const TensorView& x, const TensorView& out) = 0;

  // logits F32 [B,V] row-strided; params.size()==steps.size()==B; out_ids I32 [B].
  // Any non-finite logit → kDataLoss. Invalid params (temp<0/NaN, top_k<0, top_p∉(0,1]) → kInvalidArgument.
  virtual size_t sample_workspace_bytes(int32_t batch, int64_t vocab) const noexcept = 0;
  virtual Status sample(const TensorView& logits, std::span<const SamplingParams> params,
                        std::span<const uint64_t> steps, const TensorView& workspace,
                        const TensorView& out_ids) = 0;

  // Additive M2 extensions appended after M0 vtable entries.
  virtual Status gemm_block_fp8(const TensorView&, const Fp8BlockWeightView&, const TensorView&) {
    return unimplemented("block FP8 GEMM");
  }
  virtual Qwen4Ops* qwen4_ops() noexcept { return nullptr; }
};

}  // namespace ignis
