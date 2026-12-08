#include "ignis/models/qwen4_config.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "models/loader/json_util.h"

namespace ignis {
namespace {
using nlohmann::json;

const json& field(const json& object, const char* key) {
  static const json missing;
  const auto it = object.find(key);
  return it == object.end() ? missing : *it;
}

template <class T>
Status read(const json& object, const char* key, T& output) {
  const auto& value = field(object, key);
  if constexpr (std::is_same_v<T, int64_t>) {
    if (detail::json_i64(value, output)) return {};
  } else if constexpr (std::is_same_v<T, uint64_t>) {
    if (value.is_number_unsigned()) {
      output = value.get<uint64_t>();
      return {};
    }
  } else if constexpr (std::is_same_v<T, double>) {
    if (value.is_number()) {
      output = value.get<double>();
      if (std::isfinite(output)) return {};
    }
  } else if constexpr (std::is_same_v<T, bool>) {
    if (value.is_boolean()) {
      output = value.get<bool>();
      return {};
    }
  } else if constexpr (std::is_same_v<T, std::string>) {
    if (value.is_string() && !value.get_ref<const std::string&>().empty()) {
      output = value.get<std::string>();
      return {};
    }
  }
  return invalid_argument(str_cat("missing or invalid ", key));
}

Result<int32_t> read_i32(const json& value, std::string_view key) {
  int64_t integer;
  if (!detail::json_i64(value, integer) || integer < 0 || integer > INT32_MAX) {
    return invalid_argument(str_cat("invalid ", key));
  }
  return static_cast<int32_t>(integer);
}

Result<int32_t> read_token_id(const json& object, const char* key) {
  const auto& value = field(object, key);
  if (value.is_array() && !value.empty()) return read_i32(value.front(), key);
  return read_i32(value, key);
}

Status read_quant(const json& quant, Qwen4QuantConfig& cfg) {
  if (!quant.is_object()) return invalid_argument("quantization_config must be an object");
  cfg.present = true;
  IGNIS_RETURN_IF_ERROR(read(quant, "quant_method", cfg.quant_method));
  IGNIS_RETURN_IF_ERROR(read(quant, "activation_scheme", cfg.activation_scheme));
  IGNIS_RETURN_IF_ERROR(read(quant, "weight_per_tensor", cfg.weight_per_tensor));
  IGNIS_RETURN_IF_ERROR(read(quant, "act_per_tensor", cfg.act_per_tensor));
  const auto& block = field(quant, "weight_block_size");
  if (!block.is_array() || block.size() != 2) return invalid_argument("invalid weight_block_size");
  IGNIS_ASSIGN_OR_RETURN(cfg.block_n, read_i32(block[0], "weight_block_size[0]"));
  IGNIS_ASSIGN_OR_RETURN(cfg.block_k, read_i32(block[1], "weight_block_size[1]"));
  for (const auto* key : {"modules_to_not_convert", "modules_to_convert"}) {
    const auto& list = field(quant, key);
    if (!list.is_array()) return invalid_argument(str_cat("missing or invalid ", key));
    auto& modules = std::string_view(key) == "modules_to_convert" ? cfg.modules_to_convert
                                                                  : cfg.modules_to_not_convert;
    for (const auto& module : list) {
      if (!module.is_string() || module.get_ref<const std::string&>().empty()) {
        return invalid_argument(str_cat("invalid entry in ", key));
      }
      modules.push_back(module.get<std::string>());
    }
  }
  return cfg.validate();
}

Status read_rope(const json& text, Qwen4TextConfig& cfg) {
  const auto& rope = text.contains("rope_parameters") ? text["rope_parameters"] : text;
  if (!rope.is_object()) return invalid_argument("rope_parameters must be an object");
  if (rope.contains("rope_type") && rope["rope_type"] != "default") {
    return invalid_argument("unsupported rope_type");
  }
  IGNIS_RETURN_IF_ERROR(read(rope, "rope_theta", cfg.rope_theta));
  IGNIS_RETURN_IF_ERROR(read(rope, "partial_rotary_factor", cfg.partial_rotary_factor));
  if (text.contains("rope_parameters") && text.contains("partial_rotary_factor") &&
      text["partial_rotary_factor"] != cfg.partial_rotary_factor) {
    return invalid_argument("conflicting partial_rotary_factor values");
  }
  IGNIS_RETURN_IF_ERROR(read(rope, "mrope_interleaved", cfg.mrope_interleaved));
  const auto& sections = field(rope, "mrope_section");
  if (!sections.is_array() || sections.size() != cfg.mrope_section.size()) {
    return invalid_argument("mrope_section must contain three integers");
  }
  for (size_t i = 0; i < cfg.mrope_section.size(); ++i) {
    IGNIS_ASSIGN_OR_RETURN(cfg.mrope_section[i], read_i32(sections[i], "mrope_section"));
  }
  return {};
}

Status read_text_config(const json& text, Qwen4TextConfig& cfg) {
  const std::pair<const char*, int64_t Qwen4TextConfig::*> dimensions[] = {
      {"vocab_size", &Qwen4TextConfig::vocab_size},
      {"hidden_size", &Qwen4TextConfig::hidden_size},
      {"num_hidden_layers", &Qwen4TextConfig::num_hidden_layers},
      {"num_attention_heads", &Qwen4TextConfig::num_attention_heads},
      {"num_key_value_heads", &Qwen4TextConfig::num_key_value_heads},
      {"head_dim", &Qwen4TextConfig::head_dim},
      {"max_position_embeddings", &Qwen4TextConfig::max_position_embeddings},
      {"linear_num_key_heads", &Qwen4TextConfig::linear_num_key_heads},
      {"linear_num_value_heads", &Qwen4TextConfig::linear_num_value_heads},
      {"linear_key_head_dim", &Qwen4TextConfig::linear_key_head_dim},
      {"linear_value_head_dim", &Qwen4TextConfig::linear_value_head_dim},
      {"linear_conv_kernel_dim", &Qwen4TextConfig::linear_conv_kernel_dim},
      {"num_experts", &Qwen4TextConfig::num_experts},
      {"num_experts_per_tok", &Qwen4TextConfig::num_experts_per_tok},
      {"moe_intermediate_size", &Qwen4TextConfig::moe_intermediate_size},
      {"shared_expert_intermediate_size", &Qwen4TextConfig::shared_expert_intermediate_size},
      {"hc_count", &Qwen4TextConfig::hc_count},
      {"hc_lowrank", &Qwen4TextConfig::hc_lowrank},
      {"ple_embed_dim", &Qwen4TextConfig::ple_embed_dim},
      {"ple_conv_kernel_size", &Qwen4TextConfig::ple_conv_kernel_size},
      {"ngram_size", &Qwen4TextConfig::ngram_size},
      {"heads_per_ngram", &Qwen4TextConfig::heads_per_ngram},
      {"ngram_vocab_size_base", &Qwen4TextConfig::ngram_vocab_size_base},
      {"make_ngram_vocab_size_divisible_by", &Qwen4TextConfig::make_ngram_vocab_size_divisible_by},
      {"split_ngram_parts", &Qwen4TextConfig::split_ngram_parts},
      {"indexer_n_heads", &Qwen4TextConfig::indexer_n_heads},
      {"indexer_kv_heads", &Qwen4TextConfig::indexer_kv_heads},
      {"indexer_head_dim", &Qwen4TextConfig::indexer_head_dim},
      {"indexer_budget", &Qwen4TextConfig::indexer_budget},
      {"indexer_compress_ratio", &Qwen4TextConfig::indexer_compress_ratio},
      {"mtp_num_hidden_layers", &Qwen4TextConfig::mtp_num_hidden_layers},
      {"full_attention_interval", &Qwen4TextConfig::full_attention_interval},
  };
  for (const auto& [key, member] : dimensions) {
    IGNIS_RETURN_IF_ERROR(read(text, key, cfg.*member));
    if (cfg.*member <= 0 || cfg.*member > INT32_MAX) {
      return invalid_argument(str_cat("invalid dimension ", key));
    }
  }
  IGNIS_RETURN_IF_ERROR(read(text, "rms_norm_eps", cfg.rms_norm_eps));
  IGNIS_RETURN_IF_ERROR(read(text, "attention_bias", cfg.attention_bias));
  IGNIS_RETURN_IF_ERROR(read(text, "tie_word_embeddings", cfg.tie_word_embeddings));
  IGNIS_RETURN_IF_ERROR(read_rope(text, cfg));
  if (field(text, "mamba_ssm_dtype") != "float32")
    return invalid_argument("expected float32 mamba_ssm_dtype");

  const auto& layers = field(text, "layer_types");
  if (!layers.is_array()) return invalid_argument("missing or invalid layer_types");
  for (const auto& layer : layers) {
    if (layer == "linear_attention")
      cfg.layer_types.push_back(Qwen4LayerKind::kLinearAttention);
    else if (layer == "full_attention" || layer == "indexed_attention") {
      cfg.layer_types.push_back(Qwen4LayerKind::kIndexedAttention);
    } else {
      return invalid_argument(str_cat("invalid layer_types entry ", layer.dump()));
    }
  }

  const auto& ple_layers = field(text, "ple_layer_ids");
  if (!ple_layers.is_array()) return invalid_argument("missing or invalid ple_layer_ids");
  for (const auto& id : ple_layers) {
    IGNIS_ASSIGN_OR_RETURN(auto layer, read_i32(id, "ple_layer_ids"));
    cfg.ple_layer_ids.push_back(layer);
  }
  std::sort(cfg.ple_layer_ids.begin(), cfg.ple_layer_ids.end());
  cfg.ple_layer_ids.erase(std::unique(cfg.ple_layer_ids.begin(), cfg.ple_layer_ids.end()),
                          cfg.ple_layer_ids.end());

  if (text.contains("seed")) IGNIS_RETURN_IF_ERROR(read(text, "seed", cfg.seed));
  if (text.contains("norm_topk_prob")) {
    IGNIS_RETURN_IF_ERROR(read(text, "norm_topk_prob", cfg.norm_topk_prob));
  }
  std::string hidden_act;
  IGNIS_RETURN_IF_ERROR(read(text, "hidden_act", hidden_act));
  // transformers cff9901 configuration_qwen4_moe.py L210–212
  std::string gate = hidden_act;
  if (text.contains("output_gate_type")) {
    IGNIS_RETURN_IF_ERROR(read(text, "output_gate_type", gate));
  }
  if (gate == "sigmoid")
    cfg.linear_output_gate = GateActivation::kSigmoid;
  else if (gate == "silu")
    cfg.linear_output_gate = GateActivation::kSilu;
  else
    return invalid_argument("invalid output_gate_type");

  IGNIS_ASSIGN_OR_RETURN(cfg.eos_token_id, read_token_id(text, "eos_token_id"));
  if (!field(text, "bos_token_id").is_null()) {
    IGNIS_ASSIGN_OR_RETURN(cfg.bos_token_id, read_token_id(text, "bos_token_id"));
  }
  if (!field(text, "dtype").is_null()) {
    std::string dtype;
    IGNIS_RETURN_IF_ERROR(read(text, "dtype", dtype));
    if (dtype == "bfloat16")
      cfg.declared_dtype = DType::kBF16;
    else if (dtype == "float16")
      cfg.declared_dtype = DType::kF16;
    else if (dtype == "float32")
      cfg.declared_dtype = DType::kF32;
    else if (dtype == "float64")
      cfg.declared_dtype = DType::kF64;
    else
      return invalid_argument("invalid Qwen4 dtype");
  }
  return cfg.validate();
}

}  // namespace

int64_t Qwen4TextConfig::rotary_dim() const noexcept {
  return static_cast<int64_t>(static_cast<double>(head_dim) * partial_rotary_factor);
}
int64_t Qwen4TextConfig::hc_hidden_size() const noexcept { return hc_count * hidden_size; }
int64_t Qwen4TextConfig::linear_key_dim() const noexcept {
  return linear_num_key_heads * linear_key_head_dim;
}
int64_t Qwen4TextConfig::linear_value_dim() const noexcept {
  return linear_num_value_heads * linear_value_head_dim;
}
int64_t Qwen4TextConfig::linear_conv_dim() const noexcept {
  return 2 * linear_key_dim() + linear_value_dim();
}
int64_t Qwen4TextConfig::ngram_heads() const noexcept { return (ngram_size - 1) * heads_per_ngram; }
int64_t Qwen4TextConfig::ple_head_dim() const noexcept { return ple_embed_dim / ngram_heads(); }
int64_t Qwen4TextConfig::ple_conv_dilation() const noexcept { return ngram_size; }
int64_t Qwen4TextConfig::ple_conv_state_len() const noexcept {
  return (ple_conv_kernel_size - 1) * ple_conv_dilation();
}
std::optional<int32_t> Qwen4TextConfig::ple_index_for_layer(int32_t layer_idx) const noexcept {
  const auto id = static_cast<int64_t>(layer_idx) + 1;
  const auto it = std::lower_bound(ple_layer_ids.begin(), ple_layer_ids.end(), id);
  if (it == ple_layer_ids.end() || *it != id) return std::nullopt;
  return static_cast<int32_t>(it - ple_layer_ids.begin());
}
int32_t Qwen4TextConfig::count(Qwen4LayerKind kind) const noexcept {
  return static_cast<int32_t>(std::count(layer_types.begin(), layer_types.end(), kind));
}

Status Qwen4TextConfig::validate() const {
  for (const int64_t dim : {vocab_size,
                            hidden_size,
                            num_hidden_layers,
                            num_attention_heads,
                            num_key_value_heads,
                            head_dim,
                            max_position_embeddings,
                            linear_num_key_heads,
                            linear_num_value_heads,
                            linear_key_head_dim,
                            linear_value_head_dim,
                            linear_conv_kernel_dim,
                            num_experts,
                            num_experts_per_tok,
                            moe_intermediate_size,
                            shared_expert_intermediate_size,
                            hc_count,
                            hc_lowrank,
                            ple_embed_dim,
                            ple_conv_kernel_size,
                            ngram_size,
                            heads_per_ngram,
                            ngram_vocab_size_base,
                            make_ngram_vocab_size_divisible_by,
                            split_ngram_parts,
                            indexer_n_heads,
                            indexer_kv_heads,
                            indexer_head_dim,
                            indexer_budget,
                            indexer_compress_ratio,
                            mtp_num_hidden_layers,
                            full_attention_interval}) {
    if (dim <= 0 || dim > INT32_MAX) return invalid_argument("Qwen4 dimension out of range");
  }
  if (layer_types.size() != static_cast<size_t>(num_hidden_layers) ||
      static_cast<int64_t>(count(Qwen4LayerKind::kLinearAttention)) +
              count(Qwen4LayerKind::kIndexedAttention) !=
          num_hidden_layers) {
    return invalid_argument("layer_types must specify a supported kind for every layer");
  }
  if (num_attention_heads % num_key_value_heads || linear_num_value_heads % linear_num_key_heads) {
    return invalid_argument("attention heads must be divisible by key/value heads");
  }
  if (linear_key_dim() > (INT64_MAX - linear_value_dim()) / 2) {
    return invalid_argument("linear attention convolution dimension overflows");
  }
  if (!std::isfinite(rms_norm_eps) || rms_norm_eps <= 0 || !std::isfinite(rope_theta) ||
      rope_theta <= 0 || !std::isfinite(partial_rotary_factor) || partial_rotary_factor <= 0 ||
      partial_rotary_factor > 1) {
    return invalid_argument("invalid RMS norm or rotary parameters");
  }
  if (rotary_dim() <= 0 || rotary_dim() % 2 ||
      std::any_of(mrope_section.begin(), mrope_section.end(),
                  [](int32_t part) { return part < 0; }) ||
      std::accumulate(mrope_section.begin(), mrope_section.end(), int64_t{0}) != rotary_dim() / 2) {
    return invalid_argument("mrope_section must sum to half a positive, even rotary dimension");
  }
  if (hc_count <= 1 || ngram_size < 2 || ple_embed_dim % ngram_heads()) {
    return invalid_argument("invalid hc_count, ngram_size, or PLE head dimension");
  }
  int32_t previous = 0;
  for (const auto id : ple_layer_ids) {
    if (id <= previous || id > num_hidden_layers) return invalid_argument("invalid ple_layer_ids");
    previous = id;
  }
  if (indexer_kv_heads != 1 || indexer_head_dim < rotary_dim() ||
      indexer_budget % indexer_compress_ratio) {
    return invalid_argument("invalid indexer heads, head dimension, or budget");
  }
  if (num_experts_per_tok > num_experts) return invalid_argument("top-k exceeds num_experts");
  if (eos_token_id < 0 || eos_token_id >= vocab_size ||
      (bos_token_id && (*bos_token_id < 0 || *bos_token_id >= vocab_size))) {
    return invalid_argument("Qwen4 BOS or EOS token is outside the vocabulary");
  }
  return {};
}

Status Qwen4QuantConfig::validate() const {
  if (present && (quant_method != "fp8" || activation_scheme != "dynamic" || weight_per_tensor ||
                  act_per_tensor || block_n <= 0 || block_k <= 0)) {
    return invalid_argument("expected dynamic FP8 quantization with two positive block dimensions");
  }
  return {};
}

Result<Qwen4Config> Qwen4Config::from_json_string(std::string_view source) {
  try {
    const auto root = json::parse(source, nullptr, false);
    if (!root.is_object()) return invalid_argument("expected a Qwen4 config object");
    Qwen4Config cfg;
    IGNIS_RETURN_IF_ERROR(read(root, "model_type", cfg.model_type));
    const bool nested = root.contains("text_config");
    const auto& text = nested ? root["text_config"] : root;
    if (!text.is_object() || (nested && cfg.model_type != "qwen4_moe") ||
        field(text, "model_type") != "qwen4_moe_text") {
      return invalid_argument("expected qwen4_moe with qwen4_moe_text, or a qwen4_moe_text config");
    }
    cfg.has_vision_config = field(root, "vision_config").is_object();
    IGNIS_RETURN_IF_ERROR(read_text_config(text, cfg.text));
    if (root.contains("quantization_config")) {
      IGNIS_RETURN_IF_ERROR(read_quant(root["quantization_config"], cfg.quant));
    }
    return cfg;
  } catch (const json::exception& error) {
    return invalid_argument(error.what());
  }
}

Result<Qwen4Config> Qwen4Config::from_file(const std::filesystem::path& path) {
  IGNIS_ASSIGN_OR_RETURN(auto source, detail::read_text(path));
  auto config = from_json_string(source);
  if (!config.ok()) return config.status().with_context(path.string());
  return config;
}

}  // namespace ignis
