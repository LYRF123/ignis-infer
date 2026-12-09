#pragma once

#include <filesystem>
#include <optional>
#include <vector>
#include "ignis/core/dtype.h"

namespace ignis {

enum class ModelArch : uint8_t { kLlama, kQwen2, kQwen3, kQwen4 };
enum class RopeType : uint8_t { kDefault, kLlama3 };
struct RopeConfig {
  RopeType type = RopeType::kDefault; double theta = 10000.0;
  double factor = 1.0, low_freq_factor = 1.0, high_freq_factor = 4.0;
  int64_t original_max_position_embeddings = 8192;
};
struct ModelConfig {
  ModelArch arch{}; std::string model_type;
  int64_t vocab_size = 0, hidden_size = 0, intermediate_size = 0, num_hidden_layers = 0,
          num_attention_heads = 0, num_key_value_heads = 0, head_dim = 0, max_position_embeddings = 0;
  double rms_norm_eps = 1e-6; RopeConfig rope;
  bool tie_word_embeddings = false, qkv_bias = false, qk_norm = false;
  std::optional<DType> declared_dtype;                 // "torch_dtype" or newer "dtype"; informational
  std::vector<int32_t> eos_token_ids; std::optional<int32_t> bos_token_id;
  static Result<ModelConfig> from_json_string(std::string_view json);
  static Result<ModelConfig> from_file(const std::filesystem::path& config_json);
  Status validate() const;   // all dims>0; heads%kv==0; head_dim even; 
  int64_t q_size() const noexcept { return num_attention_heads * head_dim; }
  int64_t kv_size() const noexcept { return num_key_value_heads * head_dim; }
};

}  // namespace ignis
