#include "ignis/models/model_config.h"

#include <cmath>
#include <limits>

#include "models/loader/json_util.h"
#include "models/llama_family/rope_frequency.h"

namespace ignis {
namespace {
using nlohmann::json;

const json* field(const json& object, const char* key) {
  const auto it = object.find(key);
  return it == object.end() || it->is_null() ? nullptr : &*it;
}
Status integer(const json& object, const char* key, int64_t& result, bool required = false) {
  const auto* value = field(object, key);
  if (!value && !required) return {};
  if (!value || !detail::json_i64(*value, result)) return invalid_argument(str_cat("invalid ", key));
  return {};
}
Status number(const json& object, const char* key, double& result, bool required = false) {
  const auto* value = field(object, key);
  if (!value && !required) return {};
  if (!value || !value->is_number()) return invalid_argument(str_cat("invalid ", key));
  result = value->get<double>();
  if (!std::isfinite(result)) return invalid_argument(str_cat("non-finite ", key));
  return {};
}
Status boolean(const json& object, const char* key, bool& result) {
  const auto* value = field(object, key);
  if (!value) return {};
  if (!value->is_boolean()) return invalid_argument(str_cat("invalid ", key));
  result = value->get<bool>();
  return {};
}
Result<int32_t> token_id(const json& value, const char* key) {
  int64_t id;
  if (!detail::json_i64(value, id) || id < 0 || id > INT32_MAX) {
    return invalid_argument(str_cat("invalid ", key));
  }
  return static_cast<int32_t>(id);
}
Status read_rope(const json& object, RopeConfig& rope) {
  IGNIS_RETURN_IF_ERROR(number(object, "rope_theta", rope.theta));
  const auto* scaling = field(object, "rope_scaling");
  if (!scaling) scaling = field(object, "rope_parameters");
  if (!scaling) return {};
  if (!scaling->is_object()) return invalid_argument("invalid RoPE config");
  IGNIS_RETURN_IF_ERROR(number(*scaling, "rope_theta", rope.theta));
  const auto* type = field(*scaling, "rope_type");
  if (!type) type = field(*scaling, "type");
  if (!type || !type->is_string()) return invalid_argument("invalid rope_type");
  if (*type == "default") return {};
  if (*type != "llama3") return unimplemented(str_cat("rope_type ", type->dump()));
  rope.type = RopeType::kLlama3;
  IGNIS_RETURN_IF_ERROR(number(*scaling, "factor", rope.factor, true));
  IGNIS_RETURN_IF_ERROR(number(*scaling, "low_freq_factor", rope.low_freq_factor, true));
  IGNIS_RETURN_IF_ERROR(number(*scaling, "high_freq_factor", rope.high_freq_factor, true));
  return integer(*scaling, "original_max_position_embeddings",
                 rope.original_max_position_embeddings, true);
}
}  // namespace

Result<ModelConfig> ModelConfig::from_json_string(std::string_view text) {
  try {
    const auto object = json::parse(text, nullptr, false);
    if (!object.is_object()) return invalid_argument("invalid config JSON object");
    const auto* type = field(object, "model_type");
    if (!type || !type->is_string()) return invalid_argument("invalid model_type");
    ModelConfig cfg;
    cfg.model_type = type->get<std::string>();
    if (cfg.model_type == "llama") cfg.arch = ModelArch::kLlama;
    else if (cfg.model_type == "qwen2") cfg.arch = ModelArch::kQwen2;
    else if (cfg.model_type == "qwen3") cfg.arch = ModelArch::kQwen3;
    else return unimplemented(str_cat("model_type ", cfg.model_type));

    IGNIS_RETURN_IF_ERROR(integer(object, "vocab_size", cfg.vocab_size, true));
    IGNIS_RETURN_IF_ERROR(integer(object, "hidden_size", cfg.hidden_size, true));
    IGNIS_RETURN_IF_ERROR(integer(object, "intermediate_size", cfg.intermediate_size, true));
    IGNIS_RETURN_IF_ERROR(integer(object, "num_hidden_layers", cfg.num_hidden_layers, true));
    IGNIS_RETURN_IF_ERROR(integer(object, "num_attention_heads", cfg.num_attention_heads, true));
    IGNIS_RETURN_IF_ERROR(integer(object, "max_position_embeddings", cfg.max_position_embeddings,
                                  true));
    if (cfg.num_attention_heads <= 0 || cfg.hidden_size <= 0) {
      return invalid_argument("nonpositive head count or hidden size");
    }
    cfg.num_key_value_heads = cfg.num_attention_heads;
    cfg.head_dim = cfg.arch == ModelArch::kQwen3 ? 128 : cfg.hidden_size / cfg.num_attention_heads;
    if (!field(object, "head_dim") && cfg.arch != ModelArch::kQwen3 &&
        cfg.hidden_size % cfg.num_attention_heads != 0) {
      return invalid_argument("hidden_size must divide into attention heads");
    }
    IGNIS_RETURN_IF_ERROR(integer(object, "num_key_value_heads", cfg.num_key_value_heads));
    IGNIS_RETURN_IF_ERROR(integer(object, "head_dim", cfg.head_dim));
    IGNIS_RETURN_IF_ERROR(number(object, "rms_norm_eps", cfg.rms_norm_eps));
    IGNIS_RETURN_IF_ERROR(read_rope(object, cfg.rope));
    cfg.qk_norm = cfg.arch == ModelArch::kQwen3;
    cfg.qkv_bias = cfg.arch == ModelArch::kQwen2;
    if (!cfg.qkv_bias) IGNIS_RETURN_IF_ERROR(boolean(object, "attention_bias", cfg.qkv_bias));
    IGNIS_RETURN_IF_ERROR(boolean(object, "tie_word_embeddings", cfg.tie_word_embeddings));

    const auto* act = field(object, "hidden_act");
    if (!act || *act != "silu") return unimplemented("hidden_act must be silu");
    for (const char* key : {"mlp_bias", "use_sliding_window", "interleaved", "rope_interleaved", "use_mrope"}) {
      bool enabled = false;
      IGNIS_RETURN_IF_ERROR(boolean(object, key, enabled));
      if (enabled) return unimplemented(key);
    }
    if (const auto* sliding = field(object, "sliding_window"); sliding && !object.contains("use_sliding_window")) {
      if (*sliding != 0 && *sliding != false) return unimplemented("sliding_window");
    }
    if (const auto* types = field(object, "layer_types")) {
      if (!types->is_array()) return invalid_argument("invalid layer_types");
      for (const auto& entry : *types) {
        if (entry != "full_attention") return unimplemented("non-full attention layer");
      }
    }
    for (const auto* container : {&object, field(object, "rope_parameters"), field(object, "rope_scaling")}) {
      if (!container || !container->is_object()) continue;
      double rotary = 1;
      IGNIS_RETURN_IF_ERROR(number(*container, "partial_rotary_factor", rotary));
      if (rotary != 1) return unimplemented("partial rotary");
      int64_t rotary_dim = cfg.head_dim;
      IGNIS_RETURN_IF_ERROR(integer(*container, "rotary_dim", rotary_dim));
      if (rotary_dim != cfg.head_dim) return unimplemented("partial rotary");
    }
    if (field(object, "quantization_config")) return unimplemented("quantization_config");
    for (const auto* key : {"num_experts", "num_local_experts", "num_experts_per_tok"}) {
      if (const auto* experts = field(object, key); experts && *experts != 0 && *experts != 1) {
        return unimplemented("mixture of experts");
      }
    }

    const auto* dtype = field(object, "dtype");
    if (!dtype) dtype = field(object, "torch_dtype");
    if (dtype) {
      if (!dtype->is_string()) return invalid_argument("invalid declared dtype");
      const auto& name = dtype->get_ref<const std::string&>();
      if (name == "float32") cfg.declared_dtype = DType::kF32;
      else if (name == "float16") cfg.declared_dtype = DType::kF16;
      else if (name == "bfloat16") cfg.declared_dtype = DType::kBF16;
      else if (name == "float64") cfg.declared_dtype = DType::kF64;
      else {
        IGNIS_ASSIGN_OR_RETURN(auto parsed, dtype_from_name(name));
        cfg.declared_dtype = parsed;
      }
    }
    if (const auto* bos = field(object, "bos_token_id")) {
      IGNIS_ASSIGN_OR_RETURN(auto id, token_id(*bos, "bos_token_id"));
      cfg.bos_token_id = id;
    }
    if (const auto* eos = field(object, "eos_token_id")) {
      if (eos->is_array()) {
        for (const auto& item : *eos) {
          IGNIS_ASSIGN_OR_RETURN(auto id, token_id(item, "eos_token_id"));
          cfg.eos_token_ids.push_back(id);
        }
      } else {
        IGNIS_ASSIGN_OR_RETURN(auto id, token_id(*eos, "eos_token_id"));
        cfg.eos_token_ids.push_back(id);
      }
    }
    IGNIS_RETURN_IF_ERROR(cfg.validate());
    return cfg;
  } catch (const json::exception& e) {
    return invalid_argument(str_cat("config JSON: ", e.what()));
  }
}

Result<ModelConfig> ModelConfig::from_file(const std::filesystem::path& config_json) {
  IGNIS_ASSIGN_OR_RETURN(auto text, detail::read_text(config_json));
  auto cfg = from_json_string(text);
  if (!cfg.ok()) return cfg.status().with_context(config_json.string());
  return cfg;
}

Status ModelConfig::validate() const {
  if (arch != ModelArch::kLlama && arch != ModelArch::kQwen2 && arch != ModelArch::kQwen3 &&
      arch != ModelArch::kQwen4) {
    return unimplemented("model architecture");
  }
  if (arch != ModelArch::kQwen2 && qkv_bias) {
    return unimplemented("attention_bias requires unsupported output projection bias");
  }
  for (auto dimension : {vocab_size, hidden_size, intermediate_size, num_hidden_layers,
                         num_attention_heads, num_key_value_heads, head_dim, max_position_embeddings}) {
    if (dimension <= 0 || dimension > INT32_MAX) return invalid_argument("invalid model dimension");
  }
  int64_t merged;
  if (num_attention_heads % num_key_value_heads != 0 || head_dim % 2 != 0 ||
      __builtin_add_overflow(q_size(), 2 * kv_size(), &merged)) {
    return invalid_argument("invalid attention dimensions");
  }
  const auto positive_f32 = [](double value) {
    return value > 0 && value <= std::numeric_limits<float>::max() && static_cast<float>(value) > 0;
  };
  if (!positive_f32(rms_norm_eps) || !positive_f32(rope.theta)) {
    return invalid_argument("invalid epsilon or theta");
  }
  if (rope.type == RopeType::kLlama3) {
    if (!positive_f32(rope.factor) || rope.factor < 1 || !positive_f32(rope.low_freq_factor) ||
        !positive_f32(rope.high_freq_factor) || !(static_cast<float>(rope.low_freq_factor) <
        static_cast<float>(rope.high_freq_factor)) || rope.original_max_position_embeddings <= 0) {
      return invalid_argument("invalid llama3 RoPE scaling");
    }
  } else if (rope.type != RopeType::kDefault) {
    return unimplemented("unsupported RoPE type");
  }
  // For theta below one, the largest inverse frequency is at the last pair.
  // Llama 3 scaling also preserves the ordering of inverse frequencies.
  const auto peak_index = rope.theta < 1 ? head_dim / 2 - 1 : 0;
  const float peak = detail::rope_inverse_frequency(*this, peak_index);
  if (!detail::finite_rope_angles(peak, max_position_embeddings - 1)) {
    return invalid_argument("non-finite RoPE frequency or angle");
  }
  if (bos_token_id && (*bos_token_id < 0 || *bos_token_id >= vocab_size)) {
    return invalid_argument("bos_token_id outside vocabulary");
  }
  for (const auto id : eos_token_ids) {
    if (id < 0 || id >= vocab_size) return invalid_argument("eos_token_id outside vocabulary");
  }
  return {};
}

}  // namespace ignis
