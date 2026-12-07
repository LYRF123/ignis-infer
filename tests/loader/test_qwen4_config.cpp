#include <fstream>
#include <nlohmann/json.hpp>

#include "ignis/models/qwen4_config.h"
#include "support/test_env.h"

namespace ignis::test {
namespace {
using nlohmann::json;

const auto kUpstreamConfig = std::filesystem::path(IGNIS_QWEN4_TEST_DATA) / "config.json";

TEST(Qwen4Config, ParsesUpstreamAndDerivesDimensions) {
  const auto cfg = Qwen4Config::from_file(kUpstreamConfig);
  ASSERT_TRUE(cfg.ok()) << cfg.status();
  const auto& t = cfg->text;
  EXPECT_EQ(cfg->model_type, "qwen4_moe");
  EXPECT_TRUE(cfg->has_vision_config);
  EXPECT_EQ(t.rotary_dim(), 64);
  EXPECT_EQ(t.hc_hidden_size(), 8192);
  EXPECT_EQ(t.linear_key_dim(), 2048);
  EXPECT_EQ(t.linear_value_dim(), 4096);
  EXPECT_EQ(t.linear_conv_dim(), 8192);
  EXPECT_EQ(t.ngram_heads(), 16);
  EXPECT_EQ(t.ple_head_dim(), 128);
  EXPECT_EQ(t.ple_conv_dilation(), 3);
  EXPECT_EQ(t.ple_conv_state_len(), 9);
  EXPECT_EQ(t.count(Qwen4LayerKind::kLinearAttention), 30);
  EXPECT_EQ(t.count(Qwen4LayerKind::kIndexedAttention), 10);
  EXPECT_EQ(t.ple_index_for_layer(1), 0);
  EXPECT_EQ(t.ple_index_for_layer(2), std::nullopt);
  EXPECT_EQ(t.seed, 1234u);
  EXPECT_TRUE(t.norm_topk_prob);
  EXPECT_EQ(t.linear_output_gate, GateActivation::kSigmoid);
  EXPECT_EQ(t.eos_token_id, 248044);
  EXPECT_EQ(t.bos_token_id, 248044);
  EXPECT_EQ(t.declared_dtype, DType::kBF16);
  EXPECT_EQ(cfg->quant.block_n, 128);
  EXPECT_EQ(cfg->quant.block_k, 128);
  EXPECT_EQ(cfg->quant.modules_to_not_convert.size(), 809u);
  EXPECT_EQ(cfg->quant.modules_to_convert,
            std::vector<std::string>{"ple.ple_embedding.ngram_embedding"});
}

TEST(Qwen4Config, TextOnlyGateDefaultAndPleNormalization) {
  std::ifstream input(kUpstreamConfig);
  ASSERT_TRUE(input);
  auto text = json::parse(input).at("text_config");
  text.erase("output_gate_type");
  text["ple_layer_ids"] = {40, 2, 3, 2};
  text["eos_token_id"] = {248044, 248046};
  const auto parsed = Qwen4Config::from_json_string(text.dump());
  ASSERT_TRUE(parsed.ok()) << parsed.status();
  EXPECT_FALSE(parsed->quant.present);
  EXPECT_FALSE(parsed->has_vision_config);
  EXPECT_EQ(parsed->text.linear_output_gate, GateActivation::kSilu);
  EXPECT_EQ(parsed->text.ple_layer_ids, (std::vector<int32_t>{2, 3, 40}));
  EXPECT_EQ(parsed->text.ple_index_for_layer(39), 2);
  EXPECT_EQ(parsed->text.eos_token_id, 248044);
}

TEST(Qwen4Config, RejectsInvalidAndMissingFields) {
  std::ifstream input(kUpstreamConfig);
  ASSERT_TRUE(input);
  const auto upstream = json::parse(input);
  const std::pair<const char*, json> corruptions[] = {
      {"/model_type", "qwen2"},
      {"/text_config/hidden_size", 0},
      {"/text_config/vocab_size", -1},
      {"/text_config/hc_lowrank", uint64_t{1} << 63},
      {"/text_config/layer_types", json::array()},
      {"/text_config/layer_types/0", "unknown"},
      {"/text_config/num_key_value_heads", 3},
      {"/text_config/linear_num_key_heads", 3},
      {"/text_config/head_dim", 252},
      {"/text_config/rope_parameters/partial_rotary_factor", 1.25},
      {"/text_config/rope_parameters/mrope_section", {11, 10, 10}},
      {"/text_config/rope_parameters/mrope_section/0", -1},
      {"/text_config/rope_parameters/rope_theta", 0},
      {"/text_config/hc_count", 1},
      {"/text_config/ple_embed_dim", 2047},
      {"/text_config/ngram_size", 1},
      {"/text_config/ple_layer_ids/0", 0},
      {"/text_config/ple_layer_ids/0", 41},
      {"/text_config/indexer_kv_heads", 2},
      {"/text_config/indexer_head_dim", 63},
      {"/text_config/indexer_budget", 2047},
      {"/text_config/num_experts_per_tok", 257},
      {"/text_config/output_gate_type", "relu"},
      {"/text_config/eos_token_id", 248320},
      {"/quantization_config/quant_method", "int8"},
      {"/quantization_config/activation_scheme", "static"},
      {"/quantization_config/weight_per_tensor", true},
      {"/quantization_config/act_per_tensor", true},
      {"/quantization_config/weight_block_size", {128}},
      {"/quantization_config/weight_block_size/1", 0},
      {"/quantization_config/modules_to_not_convert", {false}},
  };
  for (const auto& [path, value] : corruptions) {
    auto source = upstream;
    source[json::json_pointer(path)] = value;
    const auto result = Qwen4Config::from_json_string(source.dump());
    EXPECT_EQ(result.status().code(), StatusCode::kInvalidArgument) << path << ' ' << value;
  }
  for (const auto* key : {"layer_types", "ple_layer_ids", "rope_parameters", "hidden_size",
                          "hidden_act", "mamba_ssm_dtype", "eos_token_id"}) {
    auto source = upstream;
    source["text_config"].erase(key);
    EXPECT_EQ(Qwen4Config::from_json_string(source.dump()).status().code(),
              StatusCode::kInvalidArgument)
        << key;
  }
  EXPECT_EQ(Qwen4Config::from_json_string("{").status().code(), StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace ignis::test
