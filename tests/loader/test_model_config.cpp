#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "ignis/models/model_config.h"

namespace ignis {
namespace {
using nlohmann::json;

json small() {
  return {{"model_type","llama"}, {"vocab_size", 320}, {"hidden_size", 64},
          {"intermediate_size", 96}, {"num_hidden_layers", 2}, {"num_attention_heads", 4},
          {"max_position_embeddings", 256}, {"hidden_act", "silu"}};
}
TEST(ModelConfig, DimensionsDefaultsDtypesAndIds) {
  auto source = small();
  source["num_key_value_heads"] = nullptr;
  source["head_dim"] = nullptr;
  source["eos_token_id"] = {300, 301};
  source["bos_token_id"] = 302;
  source["dtype"] = "float32";
  source["torch_dtype"] = "bfloat16";
  auto cfg = ModelConfig::from_json_string(source.dump());
  ASSERT_TRUE(cfg.ok()) << cfg.status();
  EXPECT_EQ(cfg->num_key_value_heads, 4);
  EXPECT_EQ(cfg->head_dim, 16);
  EXPECT_EQ(cfg->rms_norm_eps, 1e-6);
  EXPECT_EQ(cfg->rope.theta, 10000);
  EXPECT_EQ(cfg->rope.type, RopeType::kDefault);
  EXPECT_FALSE(cfg->tie_word_embeddings);
  EXPECT_FALSE(cfg->qkv_bias);
  EXPECT_FALSE(cfg->qk_norm);
  EXPECT_EQ(cfg->eos_token_ids, (std::vector<int32_t>{300, 301}));
  EXPECT_EQ(cfg->bos_token_id.value(), 302);
  EXPECT_EQ(cfg->declared_dtype.value(), DType::kF32);
  source["model_type"] = "qwen3";
  source["attention_bias"] = false;
  source["rope_theta"] = 1'000'000;
  cfg = ModelConfig::from_json_string(source.dump());
  ASSERT_TRUE(cfg.ok()) << cfg.status();
  EXPECT_EQ(cfg->head_dim, 128);
  EXPECT_EQ(cfg->rope.theta, 1e6);
  EXPECT_FALSE(cfg->qkv_bias);
  EXPECT_TRUE(cfg->qk_norm);
}
TEST(ModelConfig, RequiredAndUnsupportedFields) {
  for (const char* required : {"vocab_size", "hidden_size", "intermediate_size",
                               "num_hidden_layers", "num_attention_heads", "max_position_embeddings"}) {
    auto source = small();
    source.erase(required);
    EXPECT_EQ(ModelConfig::from_json_string(source.dump()).status().code(), StatusCode::kInvalidArgument);
  }
  const std::pair<const char*, json> unsupported[] = {
      {"model_type", "unknown"}, {"hidden_act", "gelu"}, {"mlp_bias", true},
      {"use_sliding_window", true}, {"partial_rotary_factor", 0.5},
      {"rope_scaling", {{"rope_type", "yarn"}}}, {"rope_scaling", {{"type", "dynamic"}}},
      {"rope_scaling", {{"type", "linear"}}}, {"quantization_config", json::object()},
  };
  for (const auto& [key, value] : unsupported) {
    auto source = small();
    source[key] = value;
    EXPECT_EQ(ModelConfig::from_json_string(source.dump()).status().code(), StatusCode::kUnimplemented)
        << key;
  }
  auto source = small();
  source["head_dim"] = 15;
  EXPECT_EQ(ModelConfig::from_json_string(source.dump()).status().code(), StatusCode::kInvalidArgument);
  source["head_dim"] = 16;
  source["num_key_value_heads"] = 3;
  EXPECT_EQ(ModelConfig::from_json_string(source.dump()).status().code(), StatusCode::kInvalidArgument);
  source["num_key_value_heads"] = 2;
  source["rope_scaling"] = {{"type", "default"}};
  EXPECT_EQ(ModelConfig::from_json_string(source.dump())->rope.type, RopeType::kDefault);
}

// Published config.json values from Qwen/Qwen2.5-0.5B, Qwen/Qwen3-0.6B, and unsloth/Llama-3.2-1B.
TEST(ModelConfig, ReferenceSnapshots) {
  const auto qwen2 = ModelConfig::from_json_string(R"({
    "architectures":["Qwen2ForCausalLM"], "attention_dropout":0.0, "bos_token_id":151643,
    "eos_token_id":151643, "hidden_act":"silu", "hidden_size":896, "initializer_range":0.02,
    "intermediate_size":4864, "max_position_embeddings":32768, "max_window_layers":24,
    "model_type":"qwen2", "num_attention_heads":14, "num_hidden_layers":24, "num_key_value_heads":2,
    "rms_norm_eps":1e-06, "rope_theta":1000000.0, "sliding_window":32768,
    "tie_word_embeddings":true, "torch_dtype":"bfloat16", "transformers_version":"4.40.1",
    "use_cache":true, "use_mrope":false, "use_sliding_window":false, "vocab_size":151936
  })");
  ASSERT_TRUE(qwen2.ok()) << qwen2.status();
  EXPECT_EQ(qwen2->q_size(), 896);
  EXPECT_EQ(qwen2->num_key_value_heads, 2);
  EXPECT_TRUE(qwen2->tie_word_embeddings);
  EXPECT_TRUE(qwen2->qkv_bias);
  auto qwen2_null = small();
  qwen2_null["model_type"] = "qwen2";
  qwen2_null["attention_bias"] = nullptr;
  EXPECT_TRUE(ModelConfig::from_json_string(qwen2_null.dump())->qkv_bias);

  const auto qwen3 = ModelConfig::from_json_string(R"({
    "architectures":["Qwen3ForCausalLM"], "attention_bias":false, "attention_dropout":0.0,
    "bos_token_id":151643, "eos_token_id":151645, "head_dim":128, "hidden_act":"silu",
    "hidden_size":1024, "initializer_range":0.02, "intermediate_size":3072,
    "max_position_embeddings":40960, "max_window_layers":28, "model_type":"qwen3",
    "num_attention_heads":16, "num_hidden_layers":28, "num_key_value_heads":8,
    "rms_norm_eps":1e-06, "rope_scaling":null, "rope_theta":1000000, "sliding_window":null,
    "tie_word_embeddings":true, "torch_dtype":"bfloat16", "transformers_version":"4.51.0",
    "use_cache":true, "use_sliding_window":false, "vocab_size":151936
  })");
  ASSERT_TRUE(qwen3.ok()) << qwen3.status();
  EXPECT_EQ(qwen3->head_dim, 128);
  EXPECT_EQ(qwen3->q_size(), 2048);
  EXPECT_TRUE(qwen3->qk_norm);
  EXPECT_EQ(qwen3->eos_token_ids, (std::vector<int32_t>{151645}));

  const auto llama = ModelConfig::from_json_string(R"({
    "architectures":["LlamaForCausalLM"], "attention_bias":false, "attention_dropout":0.0,
    "bos_token_id":128000, "eos_token_id":128001, "head_dim":64, "hidden_act":"silu",
    "hidden_size":2048, "initializer_range":0.02, "intermediate_size":8192,
    "max_position_embeddings":131072, "mlp_bias":false, "model_type":"llama",
    "num_attention_heads":32, "num_hidden_layers":16, "num_key_value_heads":8, "pad_token_id":128004,
    "pretraining_tp":1, "rms_norm_eps":1e-05, "rope_scaling":{
      "factor":32.0,"high_freq_factor":4.0,"low_freq_factor":1.0,
      "original_max_position_embeddings":8192,"rope_type":"llama3"
    }, "rope_theta":500000.0, "tie_word_embeddings":true, "torch_dtype":"bfloat16",
    "transformers_version":"4.52.4", "unsloth_fixed":true, "use_cache":true, "vocab_size":128256
  })");
  ASSERT_TRUE(llama.ok()) << llama.status();
  EXPECT_EQ(llama->rope.type, RopeType::kLlama3);
  EXPECT_EQ(llama->rope.factor, 32);
  EXPECT_EQ(llama->rope.theta, 5e5);
  EXPECT_TRUE(llama->tie_word_embeddings);
}

TEST(ModelConfig, RejectsUnsupportedOutputProjectionBias) {
  for (const char* arch : {"llama", "qwen3"}) {
    auto source = small();
    source["model_type"] = arch;
    auto direct = ModelConfig::from_json_string(source.dump()).value();
    direct.qkv_bias = true;
    EXPECT_EQ(direct.validate().code(), StatusCode::kUnimplemented);
    source["attention_bias"] = true;
    EXPECT_EQ(ModelConfig::from_json_string(source.dump()).status().code(),
              StatusCode::kUnimplemented);
  }
  auto qwen2 = small();
  qwen2["model_type"] = "qwen2";
  qwen2["attention_bias"] = true;
  auto cfg = ModelConfig::from_json_string(qwen2.dump());
  ASSERT_TRUE(cfg.ok()) << cfg.status();
  EXPECT_TRUE(cfg->qkv_bias);
}

TEST(ModelConfig, RejectsNonFiniteRopeFrequencyAndPositionAngle) {
  auto source = small();
  source["head_dim"] = 64;
  auto cfg = ModelConfig::from_json_string(source.dump()).value();
  for (const double theta : {1e-40, 1e-38}) {
    cfg.rope.theta = theta;
    EXPECT_EQ(cfg.validate().code(), StatusCode::kInvalidArgument);
    source["rope_theta"] = theta;
    EXPECT_EQ(ModelConfig::from_json_string(source.dump()).status().code(),
              StatusCode::kInvalidArgument);
  }
}

}  // namespace
}  // namespace ignis
