#include "ignis/models/llama_family.h"

#include <cmath>

#include "backend/cpu_ref/validate.h"
#include "ignis/models/rope.h"
#include "models/llama_family/forward_plan.h"
#include "models/llama_family/llama_weights.h"

namespace ignis {

struct LlamaFamilyModel::Impl {
  ModelConfig config;
  RuntimeLimits limits;
  Backend* backend;
  std::shared_ptr<const WeightStore> store;
  detail::LlamaWeights weights;
  RopeTables rope;
  size_t arena_bytes;
  float scale;
};

LlamaFamilyModel::LlamaFamilyModel(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
LlamaFamilyModel::~LlamaFamilyModel() = default;
const ModelConfig& LlamaFamilyModel::config() const noexcept { return impl_->config; }
const RuntimeLimits& LlamaFamilyModel::limits() const noexcept { return impl_->limits; }
size_t LlamaFamilyModel::arena_bytes() const noexcept { return impl_->arena_bytes; }

Result<std::unique_ptr<LlamaFamilyModel>> LlamaFamilyModel::load(
    const ModelConfig& cfg, std::shared_ptr<const WeightStore> weights, Backend& backend,
    const RuntimeLimits& limits, Allocator& alloc) {
  if (cfg.arch == ModelArch::kQwen4) return invalid_argument("Qwen4 requires a hybrid model");
  IGNIS_RETURN_IF_ERROR(cfg.validate());
  if (!weights || limits.max_num_seqs <= 0 || limits.max_num_tokens <= 0 || limits.max_seq_len <= 0 ||
      limits.max_seq_len > cfg.max_position_embeddings) {
    return invalid_argument("invalid model limits or weight store");
  }
  if (backend.device() != Device::cpu() || alloc.device() != backend.device()) {
    return unimplemented("M0 model requires CPU backend and allocator");
  }
  const int64_t dimensions[][2] = {{cfg.vocab_size, cfg.hidden_size},
      {cfg.q_size(), cfg.hidden_size}, {cfg.kv_size(), cfg.hidden_size},
      {cfg.intermediate_size, cfg.hidden_size}, {limits.max_num_tokens, cfg.vocab_size}};
  for (const auto& dims : dimensions) {
    const auto shape = Shape::from_dims(dims);
    if (!shape.ok() || static_cast<uint64_t>(shape->numel()) > SIZE_MAX / sizeof(float)) {
      return invalid_argument("model tensor size overflow");
    }
  }
  IGNIS_ASSIGN_OR_RETURN(auto plan, detail::ForwardPlan::create(
      cfg, backend, limits.max_num_tokens, limits.max_num_tokens, limits.max_seq_len));
  IGNIS_ASSIGN_OR_RETURN(auto bound, detail::bind_llama_weights(cfg, *weights));
  IGNIS_ASSIGN_OR_RETURN(auto rope, build_rope_tables(cfg, limits.max_seq_len, alloc));
  auto impl = std::make_unique<Impl>(Impl{cfg, limits, &backend, std::move(weights), std::move(bound),
      std::move(rope), plan.total_bytes, static_cast<float>(1.0 / std::sqrt(double(cfg.head_dim)))});
  return std::unique_ptr<LlamaFamilyModel>(new LlamaFamilyModel(std::move(impl)));
}

Result<std::unique_ptr<LlamaFamilyModel>> LlamaFamilyModel::load_from_dir(
    const std::filesystem::path& dir, Backend& backend, const RuntimeLimits& limits) {
  IGNIS_ASSIGN_OR_RETURN(auto cfg, ModelConfig::from_file(dir / "config.json"));
  IGNIS_ASSIGN_OR_RETURN(auto weights, WeightStore::open_dir(dir));
  return load(cfg, std::move(weights), backend, limits);
}

KvCacheConfig LlamaFamilyModel::kv_cache_config(int32_t num_blocks, int32_t block_size) const noexcept {
  const auto& cfg = config();
  return {static_cast<int32_t>(cfg.num_hidden_layers), num_blocks, block_size,
          static_cast<int32_t>(cfg.num_key_value_heads), static_cast<int32_t>(cfg.head_dim), DType::kF32};
}

Status LlamaFamilyModel::forward(const ForwardBatch& batch, PagedKvCache& kv, Arena& arena,
                                const TensorView& logits) {
  if (!detail::cpu_dense(logits, DType::kF32, 2)) {
    return invalid_argument("invalid forward logits");
  }
  return forward_impl(batch, kv, arena, logits);
}

Status LlamaFamilyModel::prefill_kv(const ForwardBatch& batch, PagedKvCache& kv, Arena& arena,
                                   const TensorView&) {
  return forward_impl(batch, kv, arena, {});
}

Status LlamaFamilyModel::forward_impl(const ForwardBatch& batch, PagedKvCache& kv, Arena& arena,
                                     const TensorView& logits) {
  using namespace detail;
  ArenaScope scope(arena);
  const auto& cfg = config();
  auto meta = batch.attn;
  const bool need_logits = logits.defined();
  const auto& cache = kv.config();
  if (batch.state || batch.state_slots.defined() || cache.index_dim ||
      !cpu_dense(batch.token_ids, DType::kI32, 1) ||
      (need_logits && (!cpu_dense(batch.logits_indices, DType::kI32, 1) ||
          batch.logits_indices.dim(0) <= 0 || batch.logits_indices.dim(0) > meta.num_tokens ||
          logits.dim(0) != batch.logits_indices.dim(0) || logits.dim(1) != cfg.vocab_size)) ||
      meta.num_tokens <= 0 || meta.num_tokens > limits().max_num_tokens ||
      meta.num_seqs <= 0 || meta.num_seqs > limits().max_num_seqs ||
      batch.token_ids.dim(0) != meta.num_tokens ||
      cache.num_layers != cfg.num_hidden_layers || cache.num_kv_heads != cfg.num_key_value_heads ||
      cache.head_dim != cfg.head_dim || cache.dtype != DType::kF32 ||
      cache.num_blocks <= 0 || cache.block_size <= 0 ||
      kv.slot_state_.size() != static_cast<size_t>(cache.num_blocks) * cache.block_size ||
      !disjoint(logits, {&batch.token_ids, &batch.logits_indices, &meta.positions,
                         &meta.slot_mapping, &meta.query_start_loc, &meta.seq_lens, &meta.block_tables})) {
    return invalid_argument("invalid forward batch, logits, or KV cache");
  }
  if (cpu_dense(meta.seq_lens, DType::kI32, 1) && meta.seq_lens.dim(0) == meta.num_seqs) {
    for (int32_t i = 0; i < meta.num_seqs; ++i) {
      if (meta.seq_lens.data_as<int32_t>()[i] > limits().max_seq_len) {
        return out_of_range("sequence exceeds model runtime limit");
      }
    }
  }
  IGNIS_RETURN_IF_ERROR(validate_attention_metadata(meta, meta.num_tokens, cache.num_blocks,
                                                    cache.block_size));
  const auto* ids = batch.token_ids.data_as<int32_t>();
  for (int32_t i = 0; i < meta.num_tokens; ++i) {
    if (ids[i] < 0 || ids[i] >= cfg.vocab_size) return out_of_range("token id outside model vocabulary");
  }
  if (need_logits) {
    const auto* indices = batch.logits_indices.data_as<int32_t>();
    for (int64_t i = 0; i < batch.logits_indices.dim(0); ++i) {
      if (indices[i] < 0 || indices[i] >= meta.num_tokens) {
        return out_of_range("logits index outside batch");
      }
    }
  }
  for (int32_t i = 0; i < cache.num_layers; ++i) {
    const auto k = kv.k(i);
    const auto v = kv.v(i);
    for (const auto* page : {&k, &v}) {
      if (!disjoint(*page, {&logits, &batch.token_ids, &batch.logits_indices, &meta.positions,
                            &meta.slot_mapping, &meta.query_start_loc, &meta.seq_lens,
                            &meta.block_tables})) return invalid_argument("batch aliases KV cache");
    }
  }
  // Preserve committed validity on validation failures. If a kernel can have
  // partially overwritten slots across layers, require a fresh write on retry.
  struct PendingWrites {
    std::span<uint8_t> state;
    std::span<const int32_t> slots;
    bool started = false;
    bool committed = false;
    ~PendingWrites() {
      for (const int32_t slot : slots) {
        if (slot < 0) continue;
        if (committed) state[slot] = kKvValid;
        else if (started) state[slot] = 0;
        else state[slot] &= kKvValid;
      }
    }
  } writes{kv.slot_state_, {meta.slot_mapping.data_as<int32_t>(),
                            static_cast<size_t>(meta.num_tokens)}};
  for (const int32_t slot : writes.slots) {
    if (slot < 0) continue;
    if (writes.state[slot] & kKvPending) return invalid_argument("duplicate KV write slot");
    writes.state[slot] |= kKvPending;
  }
  meta.kv_slot_state = writes.state;
  IGNIS_RETURN_IF_ERROR(validate_kv_access(meta, cache.block_size, meta.kv_slot_state, true));
  meta.prevalidated_kv_writes.mark_verified(meta);

  auto& backend = *impl_->backend;
  const int32_t tokens = meta.num_tokens;
  IGNIS_ASSIGN_OR_RETURN(auto plan, ForwardPlan::create(
      cfg, backend, tokens, need_logits ? static_cast<int32_t>(logits.dim(0)) : 0,
      meta.max_seq_len));
  IGNIS_ASSIGN_OR_RETURN(auto scratch, plan.allocate(arena));
  const auto& [r, x, qkv, q, ao, y, gu, a, g, workspace] = scratch;
  const auto q_width = cfg.q_size();
  const auto kv_width = cfg.kv_size();
  IGNIS_ASSIGN_OR_RETURN(auto q_proj, qkv.slice(1, 0, q_width));
  IGNIS_ASSIGN_OR_RETURN(auto k_proj, qkv.slice(1, q_width, q_width + kv_width));
  IGNIS_ASSIGN_OR_RETURN(auto v_proj, qkv.slice(1, q_width + kv_width, q_width + 2 * kv_width));
  IGNIS_ASSIGN_OR_RETURN(auto heads, ao.reshape(q.shape()));
  IGNIS_ASSIGN_OR_RETURN(auto gate, gu.slice(1, 0, cfg.intermediate_size));
  IGNIS_ASSIGN_OR_RETURN(auto up, gu.slice(1, cfg.intermediate_size, 2 * cfg.intermediate_size));
  const auto eps = static_cast<float>(cfg.rms_norm_eps);
  const auto& weights = impl_->weights;
  const auto& rope = impl_->rope;
  IGNIS_RETURN_IF_ERROR(backend.embedding(batch.token_ids, weights.embed, r));
  for (int32_t i = 0; i < cache.num_layers; ++i) {
    const auto& layer = weights.layers[i];
    const auto k = kv.k(i);
    const auto v = kv.v(i);
    IGNIS_RETURN_IF_ERROR(backend.rmsnorm_residual(i == 0 ? r : y, i == 0 ? TensorView{} : r,
                                                  layer.input_norm, eps, x));
    IGNIS_RETURN_IF_ERROR(backend.gemm(x, layer.q, layer.qb, q_proj));
    IGNIS_RETURN_IF_ERROR(backend.gemm(x, layer.k, layer.kb, k_proj));
    IGNIS_RETURN_IF_ERROR(backend.gemm(x, layer.v, layer.vb, v_proj));
    writes.started = true;
    IGNIS_RETURN_IF_ERROR(backend.qk_norm_rope_kv_write(
        qkv, layer.q_norm, layer.k_norm, eps, rope.cos, rope.sin, meta, q, k, v));
    IGNIS_RETURN_IF_ERROR(backend.attention(q, k, v, meta, impl_->scale, workspace, heads));
    IGNIS_RETURN_IF_ERROR(backend.gemm(ao, layer.o, {}, y));
    IGNIS_RETURN_IF_ERROR(backend.rmsnorm_residual(y, r, layer.post_norm, eps, x));
    IGNIS_RETURN_IF_ERROR(backend.gemm(x, layer.gate, {}, gate));
    IGNIS_RETURN_IF_ERROR(backend.gemm(x, layer.up, {}, up));
    IGNIS_RETURN_IF_ERROR(backend.silu_mul(gu, a));
    IGNIS_RETURN_IF_ERROR(backend.gemm(a, layer.down, {}, y));
  }
  if (need_logits) {
    IGNIS_RETURN_IF_ERROR(backend.rmsnorm_residual(y, r, weights.final_norm, eps, x));
    IGNIS_RETURN_IF_ERROR(backend.embedding(batch.logits_indices, x, g));
    IGNIS_RETURN_IF_ERROR(backend.gemm(g, weights.lm_head, {}, logits));
  }
  writes.committed = true;
  return {};
}

}  // namespace ignis
