#include <algorithm>
#include <cmath>

#include "ignis/models/synthetic.h"
#include "models/quant/block_fp8.h"
#include "models/qwen4/manifest.h"
#include "models/qwen4/ple_tables.h"
#include "models/synthetic/tiny_artifacts.h"

namespace ignis {
namespace {
using nlohmann::json;

json tiny_config(const TinyQwen4Options& opts) {
  const json rope = {{"rope_type", "default"},
                     {"rope_theta", 1e7},
                     {"partial_rotary_factor", 0.25},
                     {"mrope_interleaved", true},
                     {"mrope_section", {2, 1, 1}}};
  const json text = {
      {"model_type", "qwen4_moe_text"},
      {"dtype", "bfloat16"},
      {"hidden_size", 64},
      {"vocab_size", 320},
      {"bos_token_id", 319},
      {"eos_token_id", 319},
      {"num_hidden_layers", 4},
      {"full_attention_interval", 4},
      {"num_attention_heads", 4},
      {"num_key_value_heads", 2},
      {"head_dim", 32},
      {"max_position_embeddings", 256},
      {"layer_types",
       {"linear_attention", "linear_attention", "linear_attention", "full_attention"}},
      {"attention_bias", false},
      {"tie_word_embeddings", false},
      {"rms_norm_eps", 1e-6},
      {"partial_rotary_factor", 0.25},
      {"rope_parameters", rope},
      {"linear_num_key_heads", 2},
      {"linear_num_value_heads", 4},
      {"linear_key_head_dim", 16},
      {"linear_value_head_dim", 16},
      {"linear_conv_kernel_dim", opts.linear_conv_kernel_dim},
      {"hidden_act", "silu"},
      {"output_gate_type", "sigmoid"},
      {"mamba_ssm_dtype", "float32"},
      {"num_experts", 8},
      {"num_experts_per_tok", 2},
      {"moe_intermediate_size", 32},
      {"shared_expert_intermediate_size", 32},
      {"hc_count", 4},
      {"hc_lowrank", 16},
      {"ple_layer_ids", {2}},
      {"ple_embed_dim", 64},
      {"ple_conv_kernel_size", 4},
      {"ngram_size", 3},
      {"heads_per_ngram", 2},
      {"ngram_vocab_size_base", 1000},
      {"make_ngram_vocab_size_divisible_by", 128},
      {"split_ngram_parts", 4},
      {"indexer_n_heads", 2},
      {"indexer_kv_heads", 1},
      {"indexer_head_dim", 16},
      {"indexer_budget", 8},
      {"indexer_compress_ratio", 4},
      {"mtp_num_hidden_layers", 1}};
  const json quant = {{"quant_method", "fp8"},
                      {"activation_scheme", "dynamic"},
                      {"weight_block_size", {16, 16}},
                      {"weight_per_tensor", false},
                      {"act_per_tensor", false},
                      {"modules_to_not_convert", json::array()},
                      {"modules_to_convert", {"ple.ple_embedding.ngram_embedding"}}};
  return {{"model_type", "qwen4_moe"},
          {"architectures", {"Qwen4MoeForConditionalGeneration"}},
          {"tie_word_embeddings", false},
          {"text_config", text},
          {"quantization_config", quant},
          {"vision_config", {{"depth", 1}, {"hidden_size", 16}, {"num_heads", 2}}}};
}

class FixtureWriter {
 public:
  explicit FixtureWriter(uint64_t seed) : rng_(seed) {}

  Status tensor(const detail::Qwen4TensorSpec& spec, const Qwen4QuantConfig& quant,
                json& excluded_modules) {
    using Cat = Qwen4ByteCategory;
    const std::string_view name = spec.name;
    if (spec.dtype == DType::kBF16 && spec.shape.rank() >= 2 && name.ends_with(".weight")) {
      excluded_modules.push_back(name.substr(0, name.size() - std::string_view(".weight").size()));
    }
    if (spec.dtype == DType::kI64) {
      return add(spec.name, spec.dtype, spec.shape, std::as_bytes(spec.i64_values));
    }
    if (name.ends_with(".weight_scale")) {
      const bf16_t scale{f32_to_bf16_bits(0x1p-7f)};
      return add(spec.name, spec.dtype, spec.shape, std::as_bytes(std::span(&scale, 1)));
    }
    if (spec.category == Cat::kRoutedExpertScales) {
      return add(spec.name, spec.dtype, spec.shape, std::as_bytes(std::span(scales_)));
    }

    std::vector<float> values(static_cast<size_t>(spec.shape.numel()));
    const bool norm = spec.shape.rank() == 1 && name.ends_with(".weight");
    const float radius = norm ? 0.1f : spec.category == Cat::kEmbed ? 0.5f : 0.15f;
    const float center = name.ends_with("linear_attn.norm.weight") ? 1.f : 0.f;
    for (auto& value : values) {
      rng_ = detail::splitmix64(rng_);
      const auto unit = static_cast<double>(rng_ >> 11) * 0x1p-53;
      value = static_cast<float>(center + (2 * unit - 1) * radius);
    }
    if (spec.category == Cat::kRoutedExpertsFp8) {
      quantize(values, spec.shape.dim(0), spec.shape.dim(1), quant.block_n, quant.block_k);
    } else if (spec.category == Cat::kPleTable) {
      for (auto& value : values) value *= 0x1p7f;
    }
    std::vector<std::byte> bytes(values.size() * dtype_size(spec.dtype));
    IGNIS_RETURN_IF_ERROR(convert_from_f32(values.data(), spec.dtype, bytes.data(), values.size()));
    return add(spec.name, spec.dtype, spec.shape, bytes);
  }

  Status add(std::string name, DType dtype, const Shape& shape, std::span<const std::byte> bytes) {
    const auto shard = next_shard_++ % writers_.size();
    weight_map_[name] = kShards[shard];
    total_size_ += bytes.size();
    return writers_[shard].add(std::move(name), dtype, shape, bytes);
  }

  Status finish(const std::filesystem::path& dir) {
    for (size_t i = 0; i < writers_.size(); ++i) {
      writers_[i].set_metadata("format", "pt");
      IGNIS_RETURN_IF_ERROR(writers_[i].write(dir / kShards[i]));
    }
    return detail::write_synthetic_json(
        dir / "model.safetensors.index.json",
        {{"metadata", {{"total_size", total_size_}}}, {"weight_map", std::move(weight_map_)}});
  }

 private:
  void quantize(std::vector<float>& values, int64_t rows, int64_t cols, int64_t bn, int64_t bk) {
    const int64_t blocks_k = detail::ceil_div(cols, bk);
    const auto block = [=](int64_t n, int64_t k) { return (n / bn) * blocks_k + k / bk; };
    scales_.assign(static_cast<size_t>(detail::ceil_div(rows, bn) * blocks_k), 0.f);
    for (int64_t n = 0; n < rows; ++n) {
      for (int64_t k = 0; k < cols; ++k) {
        auto& amax = scales_[block(n, k)];
        amax = std::max(amax, std::abs(values[n * cols + k]));
      }
    }
    for (auto& scale : scales_) scale = scale > 0.f ? scale / 448.f : 1.f;
    for (int64_t n = 0; n < rows; ++n) {
      for (int64_t k = 0; k < cols; ++k) values[n * cols + k] /= scales_[block(n, k)];
    }
  }

  static constexpr std::array<std::string_view, 3> kShards{"model-00001-of-00003.safetensors",
                                                           "model-00002-of-00003.safetensors",
                                                           "model-00003-of-00003.safetensors"};
  std::array<SafetensorsWriter, kShards.size()> writers_;
  json weight_map_ = json::object();
  std::vector<float> scales_;
  size_t next_shard_ = 0, total_size_ = 0;
  uint64_t rng_;
};

}  // namespace

Status write_tiny_qwen4_model(const std::filesystem::path& dir, const TinyQwen4Options& opts) {
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) return io_error(str_cat(dir.string(), ": ", ec.message()));
  try {
    auto source = tiny_config(opts);
    IGNIS_ASSIGN_OR_RETURN(const auto cfg, Qwen4Config::from_json_string(source.dump()));
    FixtureWriter writer(opts.seed);
    Qwen4Weights views;
    auto& excluded = source["quantization_config"]["modules_to_not_convert"];
    IGNIS_RETURN_IF_ERROR(detail::visit_qwen4_manifest(
        cfg, views, [&](const detail::Qwen4TensorSpec& spec, TensorView&) {
          return writer.tensor(spec, cfg.quant, excluded);
        }));
    const std::array<bf16_t, 4> stub{};
    for (const auto* name :
         {"model.visual.patch_embed.proj.weight", "model.visual.merger.linear_fc1.weight",
          "mtp.fc.weight", "mtp.layers.0.self_attn.q_proj.weight"}) {
      IGNIS_RETURN_IF_ERROR(writer.add(name, DType::kBF16, {2, 2}, std::as_bytes(std::span(stub))));
      excluded.push_back(std::string_view(name).substr(0, std::string_view(name).rfind('.')));
    }
    std::sort(excluded.begin(), excluded.end());
    IGNIS_RETURN_IF_ERROR(detail::write_synthetic_json(dir / "config.json", source));
    IGNIS_RETURN_IF_ERROR(detail::write_synthetic_json(dir / "tokenizer.json",
                                                       detail::build_synthetic_tokenizer(true)));
    return writer.finish(dir);
  } catch (const json::exception& error) {
    return invalid_argument(str_cat(dir.string(), ": ", error.what()));
  }
}

}  // namespace ignis
