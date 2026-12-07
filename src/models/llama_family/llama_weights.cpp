#include "models/llama_family/llama_weights.h"

#include <set>

#include "ignis/core/logging.h"

namespace ignis::detail {

Result<LlamaWeights> bind_llama_weights(const ModelConfig& cfg, const WeightStore& store) {
  std::set<std::string, std::less<>> bound;
  const auto get = [&](std::string name, Shape expected) -> Result<TensorView> {
    IGNIS_ASSIGN_OR_RETURN(auto view, store.get(name));
    if (view.shape() != expected) {
      return invalid_argument(str_cat(name, ": expected ", expected.to_string(),
                                      ", got ", view.shape().to_string()));
    }
    if (view.dtype() != DType::kF32 && view.dtype() != DType::kBF16 && view.dtype() != DType::kF16) {
      return invalid_argument(str_cat(name, ": unsupported weight dtype ", dtype_name(view.dtype())));
    }
    bound.insert(std::move(name));
    return view;
  };
  LlamaWeights weights;
  const auto h = cfg.hidden_size;
  const auto q = cfg.q_size();
  const auto kv = cfg.kv_size();
  const auto intermediate = cfg.intermediate_size;
  const Shape embed_shape{cfg.vocab_size, h};
  IGNIS_ASSIGN_OR_RETURN(weights.embed, get("model.embed_tokens.weight", embed_shape));
  IGNIS_ASSIGN_OR_RETURN(weights.final_norm, get("model.norm.weight", {h}));
  if (cfg.tie_word_embeddings) {
    weights.lm_head = weights.embed;
  } else {
    IGNIS_ASSIGN_OR_RETURN(weights.lm_head, get("lm_head.weight", embed_shape));
  }
  for (int64_t i = 0; i < cfg.num_hidden_layers; ++i) {
    LlamaLayerWeights layer;
    const auto prefix = str_cat("model.layers.", i, ".");
    const auto weight = [&](std::string_view suffix, Shape shape) {
      return get(prefix + std::string(suffix), shape);
    };
    IGNIS_ASSIGN_OR_RETURN(layer.input_norm, weight("input_layernorm.weight", {h}));
    IGNIS_ASSIGN_OR_RETURN(layer.post_norm, weight("post_attention_layernorm.weight", {h}));
    IGNIS_ASSIGN_OR_RETURN(layer.q, weight("self_attn.q_proj.weight", {q, h}));
    IGNIS_ASSIGN_OR_RETURN(layer.k, weight("self_attn.k_proj.weight", {kv, h}));
    IGNIS_ASSIGN_OR_RETURN(layer.v, weight("self_attn.v_proj.weight", {kv, h}));
    IGNIS_ASSIGN_OR_RETURN(layer.o, weight("self_attn.o_proj.weight", {h, q}));
    if (cfg.qkv_bias) {
      IGNIS_ASSIGN_OR_RETURN(layer.qb, weight("self_attn.q_proj.bias", {q}));
      IGNIS_ASSIGN_OR_RETURN(layer.kb, weight("self_attn.k_proj.bias", {kv}));
      IGNIS_ASSIGN_OR_RETURN(layer.vb, weight("self_attn.v_proj.bias", {kv}));
    }
    if (cfg.qk_norm) {
      IGNIS_ASSIGN_OR_RETURN(layer.q_norm, weight("self_attn.q_norm.weight", {cfg.head_dim}));
      IGNIS_ASSIGN_OR_RETURN(layer.k_norm, weight("self_attn.k_norm.weight", {cfg.head_dim}));
    }
    IGNIS_ASSIGN_OR_RETURN(layer.gate, weight("mlp.gate_proj.weight", {intermediate, h}));
    IGNIS_ASSIGN_OR_RETURN(layer.up, weight("mlp.up_proj.weight", {intermediate, h}));
    IGNIS_ASSIGN_OR_RETURN(layer.down, weight("mlp.down_proj.weight", {h, intermediate}));
    weights.layers.push_back(layer);
  }
  if (log_enabled(LogLevel::kDebug)) {
    for (const auto& name : store.names()) {
      if (bound.find(name) == bound.end()) IGNIS_LOG(kDebug, "ignoring tensor ", name);
    }
  }
  return weights;
}

}  // namespace ignis::detail
