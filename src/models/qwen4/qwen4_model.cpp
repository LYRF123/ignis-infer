#include "ignis/models/qwen4_model.h"

#include <algorithm>
#include <cmath>
#include <new>

#include "backend/cpu_ref/validate.h"
#include "ignis/models/qwen4_weights.h"
#include "ignis/models/rope.h"
#include "models/qwen4/forward_plan.h"

namespace ignis {
namespace {

struct ExpertViews {
  std::vector<Fp8BlockWeightView> gate, up, down;
};

std::vector<Fp8BlockWeightView> expert_views(const std::vector<BlockFp8Weight>& source) {
  std::vector<Fp8BlockWeightView> views;
  views.reserve(source.size());
  for (const auto& w : source) views.push_back({w.q, w.scale_inv, w.block_n, w.block_k});
  return views;
}

void observe(const Qwen4Trace& trace, Qwen4Trace::Kind kind, int32_t layer,
             const TensorView& first, const TensorView& second = {}) {
  if (trace.observe) trace.observe(trace.context, kind, layer, first, second);
}

TensorView heads(const TensorView& rows, int64_t offset, int64_t n, int64_t d, int64_t head_stride) {
  const int64_t strides[] = {rows.stride(0), head_stride, 1};
  return TensorView::make_strided(rows.data_as<float>() + offset, DType::kF32,
                                 {rows.dim(0), n, d}, strides).value();
}

Status delta(Backend& backend, Qwen4Ops& ops, const Qwen4TextConfig& c, const Qwen4DeltaNetWeights& w,
    const AttentionMetadata& meta, const TensorView& slots, const Qwen4StateStore& state, int32_t ordinal,
    detail::Qwen4Scratch scratch, const TensorView& x, const TensorView& f, bool& mutated) {
  const int64_t t = meta.num_tokens, hk = c.linear_num_key_heads, hv = c.linear_num_value_heads;
  const int64_t dk = c.linear_key_head_dim, dv = c.linear_value_head_dim, vdim = c.linear_value_dim();
  const auto qkv_raw = scratch.tensor({t, c.linear_conv_dim()});
  const auto qkv = scratch.tensor(qkv_raw.shape());
  const auto z = scratch.tensor({t, vdim});
  const auto b = scratch.tensor({t, hv});
  const auto a = scratch.tensor({t, hv});
  const auto o = scratch.tensor({t, hv, dv});
  const auto y = scratch.tensor({t, vdim});
  IGNIS_RETURN_IF_ERROR(backend.gemm(x, w.in_proj_qkv, {}, qkv_raw));
  mutated = mutated || c.linear_conv_kernel_dim > 1;
  IGNIS_RETURN_IF_ERROR(ops.causal_conv_silu(qkv_raw, w.conv1d, 1, meta, slots, state.delta_conv(ordinal), qkv));
  IGNIS_RETURN_IF_ERROR(backend.gemm(x, w.in_proj_z, {}, z));
  IGNIS_RETURN_IF_ERROR(backend.gemm(x, w.in_proj_b, {}, b));
  IGNIS_RETURN_IF_ERROR(backend.gemm(x, w.in_proj_a, {}, a));
  mutated = true;
  IGNIS_RETURN_IF_ERROR(ops.gated_delta_rule(heads(qkv, 0, hk, dk, dk),
      heads(qkv, hk * dk, hk, dk, dk), heads(qkv, 2 * hk * dk, hv, dv, dv),
      b, a, w.A_log, w.dt_bias, meta, slots, state.delta_S(ordinal), o));
  const auto act = c.linear_output_gate == GateActivation::kSigmoid ? Qwen4GateAct::kSigmoid : Qwen4GateAct::kSilu;
  IGNIS_RETURN_IF_ERROR(ops.gated_rmsnorm(o, heads(z, 0, hv, dv, dv), w.norm,
                                         static_cast<float>(c.rms_norm_eps), act, heads(y, 0, hv, dv, dv)));
  return backend.gemm(y, w.out_proj, {}, f);
}

Status qsa(Backend& backend, Qwen4Ops& ops, const Qwen4TextConfig& c, const Qwen4AttentionWeights& w,
    const RopeTables& rope, const AttentionMetadata& meta, const TensorView& slots, const TensorView& tail,
    PagedKvCache& kv, int32_t ordinal, detail::Qwen4Scratch scratch, const TensorView& x,
    const TensorView& f, const Qwen4Trace& trace, int32_t layer, bool& mutated) {
  const int64_t t = meta.num_tokens, hq = c.num_attention_heads, d = c.head_dim, di = c.indexer_head_dim;
  const auto k = kv.k(ordinal), v = kv.v(ordinal), idx = kv.index_k(ordinal);
  const auto qg = scratch.tensor({t, 2 * hq * d});
  const auto kr = scratch.tensor({t, c.num_key_value_heads * d});
  const auto vr = scratch.tensor(kr.shape());
  const auto q = scratch.tensor({t, hq, d});
  const auto iqk = scratch.tensor({t, (c.indexer_n_heads + 1) * di});
  const auto iq = scratch.tensor({t, c.indexer_n_heads, di});
  const auto selection = scratch.tensor({t, c.indexer_budget + c.indexer_compress_ratio - 1}, DType::kI32);
  const auto count = scratch.tensor({t}, DType::kI32);
  const auto result = scratch.tensor({t, hq * d});
  const auto work = scratch.tensor({static_cast<int64_t>(ops.workspace_bytes(meta.num_tokens, meta.max_seq_len))},
                                   DType::kU8);
  const auto eps = static_cast<float>(c.rms_norm_eps);
  IGNIS_RETURN_IF_ERROR(backend.gemm(x, w.q_proj, {}, qg));
  IGNIS_RETURN_IF_ERROR(backend.gemm(x, w.k_proj, {}, kr));
  IGNIS_RETURN_IF_ERROR(backend.gemm(x, w.v_proj, {}, vr));
  mutated = true;
  IGNIS_RETURN_IF_ERROR(ops.qsa_prepare(qg, kr, vr, w.q_norm, w.k_norm, eps, rope.cos, rope.sin, meta, q, k, v));
  IGNIS_RETURN_IF_ERROR(backend.gemm(x, w.indexer.index_qk_proj, {}, iqk));
  IGNIS_RETURN_IF_ERROR(ops.indexer_prepare(iqk, w.indexer.q_layernorm, w.indexer.k_layernorm,
                                           eps, rope.cos, rope.sin, meta, slots, tail, iq, idx));
  IGNIS_RETURN_IF_ERROR(ops.indexer_select(iq, idx, meta, static_cast<int32_t>(c.indexer_budget),
      static_cast<int32_t>(c.indexer_compress_ratio), work, selection, count));
  observe(trace, Qwen4Trace::Kind::kSelection, layer, selection, count);
  IGNIS_RETURN_IF_ERROR(ops.indexed_attention(q, k, v, meta, selection, count,
      static_cast<float>(1.0 / std::sqrt(double(d))), heads(qg, d, hq, d, 2 * d), work, result));
  return backend.gemm(result, w.o_proj, {}, f);
}

Status ple(Backend& backend, Qwen4Ops& ops, const Qwen4TextConfig& c, const Qwen4PleWeights& w,
    const AttentionMetadata& meta, const TensorView& slots, const TensorView& ids,
    const TensorView& ctx, const TensorView& conv, detail::Qwen4Scratch scratch, const TensorView& X,
    bool& mutated) {
  const int64_t t = meta.num_tokens, width = c.hc_hidden_size();
  const auto rows = scratch.tensor({t, c.ngram_heads()}, DType::kI64);
  const auto emb = scratch.tensor({t, c.ple_embed_dim});
  const auto key = scratch.tensor({t, width});
  const auto value = scratch.tensor({t, c.hidden_size});
  const auto work = scratch.tensor({t, 3 * width});
  const Fp8RowTableView table{w.table.shards, w.table.rows_per_shard, w.table.num_rows, w.table.dim, w.table.scale};
  mutated = true;
  IGNIS_RETURN_IF_ERROR(ops.ple_embed(ids, meta, slots, ctx, c.eos_token_id, w.layer_multipliers,
                                     w.heads_vocab_sizes, w.heads_offsets, table, rows, emb));
  IGNIS_RETURN_IF_ERROR(backend.gemm(emb, w.key_proj, {}, key));
  IGNIS_RETURN_IF_ERROR(backend.gemm(emb, w.value_proj, {}, value));
  return ops.ple_gate_conv_add(key, value, w.norm_key, w.norm_query, w.norm_conv, w.conv1d,
      static_cast<int32_t>(c.ple_conv_dilation()), static_cast<float>(c.rms_norm_eps),
      meta, slots, conv, work, X);
}

Status moe(Backend& backend, Qwen4Ops& ops, const Qwen4TextConfig& c, const Qwen4MoeWeights& w,
    const ExpertViews& experts, detail::Qwen4Scratch scratch, const TensorView& x, const TensorView& f,
    const Qwen4Trace& trace, int32_t layer) {
  const auto t = x.dim(0), h = c.hidden_size, shared = c.shared_expert_intermediate_size;
  const auto logits = scratch.tensor({t, c.num_experts});
  const auto ids = scratch.tensor({t, c.num_experts_per_tok}, DType::kI32);
  const auto weights = scratch.tensor({t, c.num_experts_per_tok});
  const auto gu = scratch.tensor({t, 2 * shared});
  const auto a = scratch.tensor({t, shared});
  const auto y = scratch.tensor({t, h});
  const auto g = scratch.tensor({t, 1});
  const auto work_bytes = ops.moe_workspace_bytes(t, h, c.moe_intermediate_size, c.num_experts,
                                                  c.num_experts_per_tok);
  const auto work = scratch.tensor({static_cast<int64_t>(work_bytes)}, DType::kU8);
  IGNIS_RETURN_IF_ERROR(backend.gemm(x, w.router, {}, logits));
  IGNIS_RETURN_IF_ERROR(ops.moe_route(logits, static_cast<int32_t>(c.num_experts_per_tok), c.norm_topk_prob, ids, weights));
  observe(trace, Qwen4Trace::Kind::kRouter, layer, ids, logits);
  IGNIS_RETURN_IF_ERROR(backend.gemm(x, w.shared_gate, {}, gu.slice(1, 0, shared).value()));
  IGNIS_RETURN_IF_ERROR(backend.gemm(x, w.shared_up, {}, gu.slice(1, shared, 2 * shared).value()));
  IGNIS_RETURN_IF_ERROR(backend.silu_mul(gu, a));
  IGNIS_RETURN_IF_ERROR(backend.gemm(a, w.shared_down, {}, y));
  IGNIS_RETURN_IF_ERROR(backend.gemm(x, w.shared_expert_gate, {}, g));
  return ops.moe_experts_fp8(x, ids, weights, experts.gate, experts.up, experts.down, y, g, work, f);
}

}  // namespace

struct Qwen4Model::Impl {
  Qwen4Config cfg;
  ModelConfig view;
  RuntimeLimits limits;
  Backend* backend;
  Qwen4Ops* ops;
  Qwen4Weights weights;
  RopeTables rope;
  std::vector<ExpertViews> experts;
  size_t arena_bytes;
};

Qwen4Model::Qwen4Model(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Qwen4Model::~Qwen4Model() = default;
const Qwen4Config& Qwen4Model::qwen4_config() const noexcept { return impl_->cfg; }
const ModelConfig& Qwen4Model::config() const noexcept { return impl_->view; }
const RuntimeLimits& Qwen4Model::limits() const noexcept { return impl_->limits; }
size_t Qwen4Model::arena_bytes() const noexcept { return impl_->arena_bytes; }
int32_t Qwen4Model::kv_block_multiple() const noexcept {
  return static_cast<int32_t>(impl_->cfg.text.indexer_compress_ratio);
}
KvCacheConfig Qwen4Model::kv_cache_config(int32_t blocks, int32_t block_size) const noexcept {
  auto cfg = CausalLM::kv_cache_config(blocks, block_size);
  cfg.num_layers = impl_->cfg.text.count(Qwen4LayerKind::kIndexedAttention);
  cfg.index_dim = static_cast<int32_t>(impl_->cfg.text.indexer_head_dim);
  cfg.index_group = kv_block_multiple();
  return cfg;
}

Result<std::unique_ptr<SequenceStateStore>> Qwen4Model::create_state_store(int32_t slots, Allocator& alloc) const {
  IGNIS_ASSIGN_OR_RETURN(auto store, Qwen4StateStore::create(impl_->cfg.text, slots, this, alloc));
  return std::unique_ptr<SequenceStateStore>(std::move(store));
}

Result<std::unique_ptr<Qwen4Model>> Qwen4Model::load(const Qwen4Config& cfg,
    std::shared_ptr<const WeightStore> store, Backend& backend, const RuntimeLimits& limits,
    std::vector<int32_t> eos, Allocator& alloc) try {
  const auto& c = cfg.text;
  IGNIS_RETURN_IF_ERROR(c.validate());
  if (!store || limits.max_num_tokens <= 0 || limits.max_num_seqs <= 0 || limits.max_seq_len <= 0 ||
      limits.max_seq_len > c.max_position_embeddings) return invalid_argument("invalid Qwen4 model limits or store");
  auto* ops = backend.qwen4_ops();
  if (!ops || backend.device() != Device::cpu() || alloc.device() != backend.device()) {
    return unimplemented("Qwen4 reference requires CPU backend with Qwen4 operators");
  }
  if (c.ngram_size != 3 || c.ple_conv_kernel_size < 2 || c.tie_word_embeddings || c.attention_bias ||
      !c.count(Qwen4LayerKind::kIndexedAttention)) {
    return invalid_argument("unsupported Qwen4 hybrid dimensions or projections");
  }
  for (const auto id : c.ple_layer_ids) {
    if (c.layer_types[id - 1] != Qwen4LayerKind::kLinearAttention) {
      return invalid_argument("Qwen4 PLE requires a linear attention layer");
    }
  }
  if (eos.empty()) eos.push_back(c.eos_token_id);
  const ModelConfig view{ModelArch::kQwen4, cfg.model_type, c.vocab_size, c.hidden_size,
      c.moe_intermediate_size, c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads,
      c.head_dim, c.max_position_embeddings, c.rms_norm_eps, {RopeType::kDefault, c.rope_theta},
      false, false, true, c.declared_dtype, std::move(eos), c.bos_token_id};
  IGNIS_RETURN_IF_ERROR(view.validate());
  IGNIS_ASSIGN_OR_RETURN(auto weights, Qwen4Weights::bind(cfg, std::move(store)));
  std::vector<ExpertViews> experts;
  experts.reserve(weights.layers.size());
  for (const auto& layer : weights.layers) {
    experts.push_back({expert_views(layer.mlp.gate), expert_views(layer.mlp.up), expert_views(layer.mlp.down)});
    if (!layer.ple) continue;
    const auto* m = layer.ple->layer_multipliers.data_as<int64_t>();
    for (int64_t j = 0; j < c.ngram_size; ++j) {
      if (m[j] <= 0 || m[j] > INT64_MAX / c.vocab_size) return data_loss("Qwen4 PLE multiplier out of range");
    }
    const auto* sizes = layer.ple->heads_vocab_sizes.data_as<int64_t>();
    for (int64_t h = 0; h < c.ngram_heads(); ++h) {
      if (sizes[h] <= 0) return data_loss("nonpositive Qwen4 PLE hash modulus");
    }
  }
  IGNIS_ASSIGN_OR_RETURN(auto rope, build_partial_rope_tables(c.rope_theta, c.rotary_dim(), limits.max_seq_len, alloc));
  IGNIS_ASSIGN_OR_RETURN(auto plan, detail::Qwen4ForwardPlan::create(
      c, *ops, limits.max_num_tokens, limits.max_num_tokens, limits.max_seq_len));
  auto impl = std::make_unique<Impl>(Impl{cfg, view, limits, &backend, ops,
      std::move(weights), std::move(rope), std::move(experts), plan.total_bytes});
  return std::unique_ptr<Qwen4Model>(new Qwen4Model(std::move(impl)));
} catch (const std::bad_alloc&) {
  return resource_exhausted("cannot allocate Qwen4 model");
}

Status Qwen4Model::forward(const ForwardBatch& batch, PagedKvCache& kv, Arena& arena, const TensorView& logits) {
  return forward_with_trace(batch, kv, arena, logits, {});
}

Status Qwen4Model::forward_with_trace(const ForwardBatch& batch, PagedKvCache& kv, Arena& arena,
                                    const TensorView& logits, const Qwen4Trace& trace) {
  if (!detail::cpu_dense(logits, DType::kF32, 2)) return invalid_argument("invalid Qwen4 logits output");
  return forward_impl(batch, kv, arena, logits, trace);
}

Status Qwen4Model::prefill_kv(const ForwardBatch& batch, PagedKvCache& kv, Arena& arena, const TensorView&) {
  return forward_impl(batch, kv, arena, {}, {});
}

Status Qwen4Model::forward_impl(const ForwardBatch& batch, PagedKvCache& kv, Arena& arena,
                               const TensorView& logits, const Qwen4Trace& trace) {
  using namespace detail;
  ArenaScope arena_scope(arena);
  auto meta = batch.attn;
  const auto& c = impl_->cfg.text;
  const auto& cache = kv.config();
  const int64_t t = meta.num_tokens, h = c.hidden_size, width = c.hc_hidden_size();
  const auto out_rows = logits.defined() ? logits.dim(0) : 0;
  auto* state = dynamic_cast<Qwen4StateStore*>(batch.state);
  if (!state || state->owner() != this || !state->matches(c) || !cpu_dense(batch.token_ids, DType::kI32, 1) ||
      batch.token_ids.dim(0) != t || t <= 0 || t > limits().max_num_tokens ||
      meta.num_seqs <= 0 || meta.num_seqs > limits().max_num_seqs ||
      !cpu_dense(batch.state_slots, DType::kI32, 1) || batch.state_slots.dim(0) != meta.num_seqs ||
      cache != kv_cache_config(cache.num_blocks, cache.block_size) || cache.block_size <= 0 ||
      cache.block_size % kv_block_multiple() || cache.num_blocks <= 0 ||
      kv.slot_state_.size() != static_cast<size_t>(cache.num_blocks) * cache.block_size ||
      (logits.defined() && (!cpu_dense(batch.logits_indices, DType::kI32, 1) ||
       out_rows <= 0 || out_rows > t || logits.dim(1) != c.vocab_size || batch.logits_indices.dim(0) != out_rows))) {
    return invalid_argument("invalid Qwen4 batch, cache, state owner, or logits");
  }
  IGNIS_RETURN_IF_ERROR(validate_attention_metadata(meta, t, cache.num_blocks, cache.block_size));
  if (meta.max_seq_len > limits().max_seq_len) return out_of_range("Qwen4 sequence exceeds runtime limit");
  const auto* slots = batch.state_slots.data_as<int32_t>();
  const auto* starts = meta.query_start_loc.data_as<int32_t>();
  const auto* lens = meta.seq_lens.data_as<int32_t>();
  const auto* mapped = meta.slot_mapping.data_as<int32_t>();
  for (int32_t b = 0; b < meta.num_seqs; ++b) {
    const int32_t slot = slots[b];
    if (slot < 0 || slot >= state->num_slots() || std::find(slots, slots + b, slot) != slots + b) {
      return invalid_argument("invalid or repeated Qwen4 state slot");
    }
    if (state->poisoned(slot) || !state->acquired(slot) ||
        state->tokens(slot) != lens[b] - (starts[b + 1] - starts[b])) {
      return failed_precondition("Qwen4 state slot is poisoned, unacquired, or out of sync");
    }
  }
  const auto* input = batch.token_ids.data_as<int32_t>();
  for (int64_t i = 0; i < t; ++i) {
    if (input[i] < 0 || input[i] >= c.vocab_size) return out_of_range("Qwen4 token id outside vocabulary");
    if (mapped[i] < 0 || !kv.in_use_[mapped[i] / cache.block_size]) {
      return invalid_argument("Qwen4 requires allocated KV write slots");
    }
  }
  for (int64_t i = 0; i < out_rows; ++i) {
    const auto index = batch.logits_indices.data_as<int32_t>()[i];
    if (index < 0 || index >= t) return out_of_range("Qwen4 logits index outside batch");
  }
  const auto io = {&batch.token_ids, &batch.logits_indices, &batch.state_slots,
                   static_cast<const TensorView*>(&meta.positions), static_cast<const TensorView*>(&meta.slot_mapping),
                   static_cast<const TensorView*>(&meta.query_start_loc), static_cast<const TensorView*>(&meta.seq_lens),
                   static_cast<const TensorView*>(&meta.block_tables)};
  const auto sv = state->storage_.view(DType::kU8, {static_cast<int64_t>(state->bytes())}).value();
  const auto kvv = kv.storage_.view(DType::kU8, {static_cast<int64_t>(kv.bytes())}).value();
  for (const auto* view : io) {
    if (!disjoint(*view, {&sv, &kvv, &logits})) return invalid_argument("Qwen4 batch aliases mutable storage");
  }
  if (!disjoint(logits, {&sv, &kvv}) || overlaps(sv, kvv)) return invalid_argument("aliased Qwen4 state, KV, or logits");

  IGNIS_ASSIGN_OR_RETURN(auto plan, Qwen4ForwardPlan::create(c, *impl_->ops, meta.num_tokens,
      static_cast<int32_t>(out_rows), meta.max_seq_len));
  IGNIS_ASSIGN_OR_RETURN(auto memory, plan.allocate(arena));
  const auto scratch_view = TensorView::make(memory, DType::kU8,
      {static_cast<int64_t>(plan.persistent_bytes + plan.temporary_bytes)}).value();
  for (const auto* view : io) {
    if (overlaps(scratch_view, *view)) return invalid_argument("Qwen4 batch aliases scratch");
  }
  if (!disjoint(scratch_view, {&sv, &kvv, &logits})) return invalid_argument("Qwen4 scratch aliases output or state");

  struct Transaction {
    std::span<uint8_t> pending;
    const int32_t* mapped;
    int32_t tokens;
    Qwen4StateStore& store;
    const int32_t* slots;
    const int32_t* lengths;
    int32_t sequences;
    bool started = false;
    bool committed = false;
    ~Transaction() {
      for (int32_t i = 0; i < tokens; ++i) {
        auto& value = pending[mapped[i]];
        if (committed) value = kKvValid;
        else if (started) value = 0;
        else value &= kKvValid;
      }
      for (int32_t i = 0; i < sequences; ++i) {
        if (committed) store.tokens_[slots[i]] = lengths[i];
        else if (started) store.poisoned_[slots[i]] = 1;
      }
    }
  } txn{kv.slot_state_, mapped, meta.num_tokens, *state, slots, lens, meta.num_seqs};
  for (int64_t i = 0; i < t; ++i) {
    auto& value = kv.slot_state_[mapped[i]];
    if (value & kKvPending) return invalid_argument("duplicate Qwen4 KV write");
    value |= kKvPending;
  }
  meta.kv_slot_state = kv.slot_state_;
  IGNIS_RETURN_IF_ERROR(validate_kv_access(meta, cache.block_size, meta.kv_slot_state, true));
  meta.prevalidated_kv_writes.mark_verified(meta);

  Qwen4Scratch persistent(memory, plan.persistent_bytes);
  const Qwen4Scratch scratch(static_cast<std::byte*>(memory) + plan.persistent_bytes, plan.temporary_bytes);
  const auto X = persistent.tensor({t, width});
  const auto x = persistent.tensor({t, h});
  const auto f = persistent.tensor({t, h});
  const auto inj = persistent.tensor({t, c.hc_count});
  const auto hc_work = persistent.tensor({t, 2 * width + c.hc_lowrank});
  auto& backend = *impl_->backend;
  auto& ops = *impl_->ops;
  const auto& weights = impl_->weights;
  const auto eps = static_cast<float>(c.rms_norm_eps);
  const auto hc_pre = [&](const Qwen4GatedResidualWeights& w) {
    return ops.hc_pre(X, w.hc_norm, w.mix_down, w.mix_up, w.inject, eps, hc_work, x, inj);
  };
  IGNIS_RETURN_IF_ERROR(backend.embedding(batch.token_ids, weights.embed_tokens, x));
  IGNIS_RETURN_IF_ERROR(ops.hc_expand(x, X));
  observe(trace, Qwen4Trace::Kind::kStreams, -1, X);
  int32_t linear = 0, indexed = 0;
  for (int32_t i = 0; i < c.num_hidden_layers; ++i) {
    const auto& layer = weights.layers[i];
    if (layer.ple) {
      const auto ordinal = *c.ple_index_for_layer(i);
      IGNIS_RETURN_IF_ERROR(ple(backend, ops, c, *layer.ple, meta, batch.state_slots,
          batch.token_ids, state->ple_ctx(ordinal), state->ple_conv(ordinal), scratch, X, txn.started));
    }
    IGNIS_RETURN_IF_ERROR(hc_pre(layer.attn_hc));
    switch (layer.kind) {
      case Qwen4LayerKind::kLinearAttention:
        IGNIS_RETURN_IF_ERROR(delta(backend, ops, c, *layer.linear, meta, batch.state_slots,
                                    *state, linear++, scratch, x, f, txn.started));
        break;
      case Qwen4LayerKind::kIndexedAttention:
        IGNIS_RETURN_IF_ERROR(qsa(backend, ops, c, *layer.attn, impl_->rope, meta, batch.state_slots,
                                  state->index_tail(indexed), kv, indexed, scratch, x, f, trace, i,
                                  txn.started));
        ++indexed;
        break;
    }
    IGNIS_RETURN_IF_ERROR(ops.hc_post(f, inj, X));
    IGNIS_RETURN_IF_ERROR(hc_pre(layer.mlp_hc));
    IGNIS_RETURN_IF_ERROR(moe(backend, ops, c, layer.mlp, impl_->experts[i], scratch, x, f, trace, i));
    IGNIS_RETURN_IF_ERROR(ops.hc_post(f, inj, X));
    observe(trace, Qwen4Trace::Kind::kStreams, i, X);
  }

  if (out_rows) {
    auto gather = scratch;
    const auto selected = gather.tensor({out_rows, width});
    const auto hidden = gather.tensor({out_rows, h});
    const auto final_work = hc_work.slice(0, 0, out_rows).value();
    const auto& mixer = weights.final_mixer;
    IGNIS_RETURN_IF_ERROR(backend.embedding(batch.logits_indices, X, selected));
    IGNIS_RETURN_IF_ERROR(ops.hc_pre(selected, mixer.hc_norm, mixer.mix_down, mixer.mix_up, {},
                                     eps, final_work, hidden, {}));
    IGNIS_RETURN_IF_ERROR(backend.gemm(hidden, weights.lm_head, {}, logits));
  }
  txn.committed = true;
  return {};
}

}  // namespace ignis
