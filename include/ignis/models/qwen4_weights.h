#pragma once

#include "ignis/models/quant.h"
#include "ignis/models/qwen4_config.h"
#include "ignis/models/weight_store.h"

namespace ignis {

struct Qwen4GatedResidualWeights {
  TensorView hc_norm, mix_down, mix_up, inject;  // The final mixer has no inject tensor.
};
struct Qwen4DeltaNetWeights {
  TensorView in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, conv1d, dt_bias, A_log, norm, out_proj;
};
struct Qwen4IndexerWeights {
  TensorView index_qk_proj, q_layernorm, k_layernorm;
};
struct Qwen4AttentionWeights {
  TensorView q_proj, k_proj, v_proj, o_proj, q_norm, k_norm;
  Qwen4IndexerWeights indexer;
};
struct Qwen4MoeWeights {
  TensorView router;
  std::vector<BlockFp8Weight> gate, up, down;
  TensorView shared_gate, shared_up, shared_down, shared_expert_gate;
};
struct Qwen4PleWeights {
  ScaledFp8Table table;
  TensorView layer_multipliers, heads_vocab_sizes, heads_offsets;
  TensorView key_proj, value_proj, norm_key, norm_query, norm_conv, conv1d;
};
struct Qwen4LayerWeights {
  Qwen4LayerKind kind;
  std::optional<Qwen4DeltaNetWeights> linear;
  std::optional<Qwen4AttentionWeights> attn;
  Qwen4MoeWeights mlp;
  Qwen4GatedResidualWeights attn_hc, mlp_hc;
  std::optional<Qwen4PleWeights> ple;
};
enum class Qwen4ByteCategory : uint8_t {
  kRoutedExpertsFp8,
  kRoutedExpertScales,
  kDeltaNet,
  kAttention,
  kIndexer,
  kSharedExperts,
  kRouter,
  kHyperConnection,
  kEmbed,
  kLmHead,
  kPleTable,
  kPleOther,
  kCount
};
inline constexpr std::array<std::string_view, static_cast<size_t>(Qwen4ByteCategory::kCount)>
    kQwen4ByteCategoryNames{"routed_experts_fp8",
                            "routed_expert_scales",
                            "delta_net",
                            "attention",
                            "indexer",
                            "shared_experts",
                            "router",
                            "hyper_connection",
                            "embed",
                            "lm_head",
                            "ple_table",
                            "ple_other"};

struct Qwen4BindReport {
  int64_t bound = 0, skipped_vision = 0, skipped_mtp = 0;
  std::array<uint64_t, static_cast<size_t>(Qwen4ByteCategory::kCount)> bytes{};
};
struct Qwen4Weights {
  std::shared_ptr<const WeightStore> store;
  TensorView embed_tokens, lm_head;
  Qwen4GatedResidualWeights final_mixer;
  std::vector<Qwen4LayerWeights> layers;
  Qwen4BindReport report;

  static Result<Qwen4Weights> bind(const Qwen4Config& cfg,
                                   std::shared_ptr<const WeightStore> store);
};

inline const WeightFilter kQwen4WeightFilter{{"model.visual.", "mtp."}};

}  // namespace ignis
