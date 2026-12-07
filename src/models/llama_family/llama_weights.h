#pragma once

#include "ignis/models/model_config.h"
#include "ignis/models/weight_store.h"

namespace ignis::detail {

struct LlamaLayerWeights {
  TensorView input_norm, post_norm, q, k, v, qb, kb, vb, o, q_norm, k_norm, gate, up, down;
};
struct LlamaWeights {
  TensorView embed, final_norm, lm_head;
  std::vector<LlamaLayerWeights> layers;
};

Result<LlamaWeights> bind_llama_weights(const ModelConfig& cfg, const WeightStore& store);

}  // namespace ignis::detail
