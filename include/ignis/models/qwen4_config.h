#pragma once

#include <array>
#include <filesystem>
#include <optional>
#include <vector>

#include "ignis/core/dtype.h"

namespace ignis {

enum class Qwen4LayerKind : uint8_t { kLinearAttention, kIndexedAttention };
enum class GateActivation : uint8_t { kSigmoid, kSilu };

struct Qwen4QuantConfig {
  bool present = false;
  std::string quant_method, activation_scheme;
  bool weight_per_tensor = false, act_per_tensor = false;
  int32_t block_n = 0, block_k = 0;
  std::vector<std::string> modules_to_not_convert, modules_to_convert;
  Status validate() const;
};

struct Qwen4TextConfig {
  int64_t vocab_size = 0, hidden_size = 0, num_hidden_layers = 0, num_attention_heads = 0,
          num_key_value_heads = 0, head_dim = 0, max_position_embeddings = 0;
  double rms_norm_eps = 1e-6, rope_theta = 0, partial_rotary_factor = 0;
  std::array<int32_t, 3> mrope_section{};
  bool mrope_interleaved = false, attention_bias = false, tie_word_embeddings = false;
  std::vector<Qwen4LayerKind> layer_types;
  int64_t linear_num_key_heads = 0, linear_num_value_heads = 0, linear_key_head_dim = 0,
          linear_value_head_dim = 0, linear_conv_kernel_dim = 0;
  GateActivation linear_output_gate = GateActivation::kSigmoid;
  int64_t num_experts = 0, num_experts_per_tok = 0, moe_intermediate_size = 0,
          shared_expert_intermediate_size = 0;
  bool norm_topk_prob = true;  // transformers cff9901 configuration_qwen4_moe.py L164
  int64_t hc_count = 0, hc_lowrank = 0;
  std::vector<int32_t> ple_layer_ids;  // Sorted, unique, and one-based.
  int64_t ple_embed_dim = 0, ple_conv_kernel_size = 0, ngram_size = 0, heads_per_ngram = 0,
          ngram_vocab_size_base = 0, make_ngram_vocab_size_divisible_by = 0, split_ngram_parts = 0;
  uint64_t seed = 1234;  // transformers cff9901 configuration_qwen4_moe.py L156
  int64_t indexer_n_heads = 0, indexer_kv_heads = 0, indexer_head_dim = 0, indexer_budget = 0,
          indexer_compress_ratio = 0;
  int64_t full_attention_interval = 0;
  int32_t eos_token_id = -1;
  std::optional<int32_t> bos_token_id;
  int64_t mtp_num_hidden_layers = 0;
  std::optional<DType> declared_dtype;

  int64_t rotary_dim() const noexcept;
  int64_t hc_hidden_size() const noexcept;
  int64_t linear_key_dim() const noexcept;
  int64_t linear_value_dim() const noexcept;
  int64_t linear_conv_dim() const noexcept;
  int64_t ngram_heads() const noexcept;
  int64_t ple_head_dim() const noexcept;
  int64_t ple_conv_dilation() const noexcept;
  int64_t ple_conv_state_len() const noexcept;
  std::optional<int32_t> ple_index_for_layer(int32_t layer_idx) const noexcept;
  int32_t count(Qwen4LayerKind kind) const noexcept;
  Status validate() const;
};

struct Qwen4Config {
  std::string model_type;
  Qwen4TextConfig text;
  Qwen4QuantConfig quant;
  bool has_vision_config = false;

  static Result<Qwen4Config> from_json_string(std::string_view json);
  static Result<Qwen4Config> from_file(const std::filesystem::path& path);
};

}  // namespace ignis
