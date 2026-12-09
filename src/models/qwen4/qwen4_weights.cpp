#include "ignis/models/qwen4_weights.h"

#include <cmath>
#include <set>

#include "models/quant/block_fp8.h"
#include "models/qwen4/manifest.h"
#include "models/qwen4/ple_tables.h"

namespace ignis {
namespace {
using Cat = Qwen4ByteCategory;
using detail::Qwen4TensorSpec;
using detail::Qwen4TensorVisitor;

constexpr std::string_view kTextPrefix = "model.language_model.";

struct Manifest {
  const Qwen4TensorVisitor& visit;

  Status tensor(TensorView& view, std::string name, std::initializer_list<int64_t> dims,
                Cat category, DType dtype = DType::kBF16,
                std::span<const int64_t> i64_values = {}) const {
    auto shape = Shape::from_dims({dims.begin(), dims.size()});
    if (!shape.ok()) return shape.status().with_context(name);
    return visit({std::move(name), *shape, dtype, category, i64_values}, view);
  }

  Status hyper(Qwen4GatedResidualWeights& weights, const Qwen4TextConfig& t,
               const std::string& prefix, bool inject) const {
    const auto hc = t.hc_hidden_size();
    IGNIS_RETURN_IF_ERROR(
        tensor(weights.hc_norm, prefix + "hc_norm.weight", {hc}, Cat::kHyperConnection));
    IGNIS_RETURN_IF_ERROR(tensor(weights.mix_down, prefix + "input_mix_weight_down.weight",
                                 {t.hc_lowrank, hc}, Cat::kHyperConnection));
    IGNIS_RETURN_IF_ERROR(tensor(weights.mix_up, prefix + "input_mix_weight_up.weight",
                                 {hc, t.hc_lowrank}, Cat::kHyperConnection));
    if (inject) {
      IGNIS_RETURN_IF_ERROR(tensor(weights.inject, prefix + "block_inject_weight.weight",
                                   {t.hc_count, hc}, Cat::kHyperConnection));
    }
    return {};
  }

  Status linear(Qwen4DeltaNetWeights& w, const Qwen4TextConfig& t, const std::string& p) const {
    constexpr auto c = Cat::kDeltaNet;
    const auto h = t.hidden_size;
    const auto v = t.linear_value_dim();
    const auto v_heads = t.linear_num_value_heads;
    const auto conv = t.linear_conv_dim();
    IGNIS_RETURN_IF_ERROR(tensor(w.in_proj_qkv, p + "in_proj_qkv.weight", {conv, h}, c));
    IGNIS_RETURN_IF_ERROR(tensor(w.in_proj_z, p + "in_proj_z.weight", {v, h}, c));
    IGNIS_RETURN_IF_ERROR(tensor(w.in_proj_b, p + "in_proj_b.weight", {v_heads, h}, c));
    IGNIS_RETURN_IF_ERROR(tensor(w.in_proj_a, p + "in_proj_a.weight", {v_heads, h}, c));
    IGNIS_RETURN_IF_ERROR(
        tensor(w.conv1d, p + "conv1d.weight", {conv, 1, t.linear_conv_kernel_dim}, c));
    IGNIS_RETURN_IF_ERROR(tensor(w.A_log, p + "A_log", {v_heads}, c));
    IGNIS_RETURN_IF_ERROR(tensor(w.dt_bias, p + "dt_bias", {v_heads}, c));
    IGNIS_RETURN_IF_ERROR(tensor(w.norm, p + "norm.weight", {t.linear_value_head_dim}, c));
    return tensor(w.out_proj, p + "out_proj.weight", {h, v}, c);
  }

  Status attention(Qwen4AttentionWeights& w, const Qwen4TextConfig& t, const std::string& p) const {
    constexpr auto c = Cat::kAttention;
    const auto h = t.hidden_size;
    const auto q = t.num_attention_heads * t.head_dim;
    const auto kv = t.num_key_value_heads * t.head_dim;
    IGNIS_RETURN_IF_ERROR(tensor(w.q_proj, p + "q_proj.weight", {2 * q, h}, c));
    IGNIS_RETURN_IF_ERROR(tensor(w.k_proj, p + "k_proj.weight", {kv, h}, c));
    IGNIS_RETURN_IF_ERROR(tensor(w.v_proj, p + "v_proj.weight", {kv, h}, c));
    IGNIS_RETURN_IF_ERROR(tensor(w.o_proj, p + "o_proj.weight", {h, q}, c));
    IGNIS_RETURN_IF_ERROR(tensor(w.q_norm, p + "q_norm.weight", {t.head_dim}, c));
    IGNIS_RETURN_IF_ERROR(tensor(w.k_norm, p + "k_norm.weight", {t.head_dim}, c));
    const auto id = t.indexer_head_dim;
    const auto combined = (t.indexer_n_heads + t.indexer_kv_heads) * id;
    IGNIS_RETURN_IF_ERROR(tensor(w.indexer.index_qk_proj, p + "indexer.index_qk_proj.weight",
                                 {combined, h}, Cat::kIndexer));
    IGNIS_RETURN_IF_ERROR(
        tensor(w.indexer.q_layernorm, p + "indexer.q_layernorm.weight", {id}, Cat::kIndexer));
    return tensor(w.indexer.k_layernorm, p + "indexer.k_layernorm.weight", {id}, Cat::kIndexer);
  }

  Status expert(BlockFp8Weight& w, const std::string& name, int64_t n, int64_t k,
                const Qwen4QuantConfig& quant) const {
    w.block_n = quant.block_n;
    w.block_k = quant.block_k;
    IGNIS_RETURN_IF_ERROR(
        tensor(w.q, name + ".weight", {n, k}, Cat::kRoutedExpertsFp8, DType::kF8E4M3));
    IGNIS_RETURN_IF_ERROR(tensor(w.scale_inv, name + ".weight_scale_inv",
                                 {detail::ceil_div(n, w.block_n), detail::ceil_div(k, w.block_k)},
                                 Cat::kRoutedExpertScales, DType::kF32));
    if (w.q.defined()) return validate_block_fp8(w).with_context(name + ".weight_scale_inv");
    return {};
  }

  Status moe(Qwen4MoeWeights& w, const Qwen4Config& cfg, const std::string& p) const {
    const auto& t = cfg.text;
    const auto h = t.hidden_size;
    const auto i = t.moe_intermediate_size;
    const auto shared = t.shared_expert_intermediate_size;
    IGNIS_RETURN_IF_ERROR(tensor(w.router, p + "gate.weight", {t.num_experts, h}, Cat::kRouter));
    IGNIS_RETURN_IF_ERROR(tensor(w.shared_gate, p + "shared_expert.gate_proj.weight", {shared, h},
                                 Cat::kSharedExperts));
    IGNIS_RETURN_IF_ERROR(
        tensor(w.shared_up, p + "shared_expert.up_proj.weight", {shared, h}, Cat::kSharedExperts));
    IGNIS_RETURN_IF_ERROR(tensor(w.shared_down, p + "shared_expert.down_proj.weight", {h, shared},
                                 Cat::kSharedExperts));
    IGNIS_RETURN_IF_ERROR(
        tensor(w.shared_expert_gate, p + "shared_expert_gate.weight", {1, h}, Cat::kSharedExperts));
    const auto count = static_cast<size_t>(t.num_experts);
    w.gate.resize(count);
    w.up.resize(count);
    w.down.resize(count);
    for (size_t e = 0; e < count; ++e) {
      const auto prefix = str_cat(p, "experts.", e, ".");
      IGNIS_RETURN_IF_ERROR(expert(w.gate[e], prefix + "gate_proj", i, h, cfg.quant));
      IGNIS_RETURN_IF_ERROR(expert(w.up[e], prefix + "up_proj", i, h, cfg.quant));
      IGNIS_RETURN_IF_ERROR(expert(w.down[e], prefix + "down_proj", h, i, cfg.quant));
    }
    return {};
  }

  Status ple(Qwen4PleWeights& w, const Qwen4TextConfig& t, int32_t index,
             const std::string& p) const {
    constexpr auto c = Cat::kPleOther;
    IGNIS_ASSIGN_OR_RETURN(const auto tables, detail::compute_ple_tables(t, index));
    const auto embedding = p + "ple_embedding.";
    const auto table = embedding + "ngram_embedding.";
    w.table.rows_per_shard = tables.rows_per_shard;
    w.table.num_rows = tables.padded_rows;
    w.table.dim = t.ple_head_dim();
    IGNIS_RETURN_IF_ERROR(tensor(w.layer_multipliers, embedding + "layer_multipliers",
                                 {t.ngram_size}, c, DType::kI64, tables.multipliers));
    IGNIS_RETURN_IF_ERROR(tensor(w.heads_vocab_sizes, embedding + "ngram_heads_vocab_sizes",
                                 {t.ngram_heads()}, c, DType::kI64, tables.vocab_sizes));
    IGNIS_RETURN_IF_ERROR(tensor(w.heads_offsets, embedding + "ngram_heads_offsets",
                                 {t.ngram_heads()}, c, DType::kI64, tables.offsets));
    TensorView scale;
    const auto scale_name = table + "weight_scale";
    IGNIS_RETURN_IF_ERROR(tensor(scale, scale_name, {1}, c));
    if (scale.defined()) {
      w.table.scale = bf16_bits_to_f32(scale.data_as<bf16_t>()[0].bits);
      if (!std::isfinite(w.table.scale) || w.table.scale <= 0.f) {
        return data_loss(str_cat(scale_name, ": expected a finite, positive scale"));
      }
    }
    w.table.shards.resize(static_cast<size_t>(t.split_ngram_parts));
    for (size_t shard = 0; shard < w.table.shards.size(); ++shard) {
      IGNIS_RETURN_IF_ERROR(
          tensor(w.table.shards[shard], str_cat(table, "shard_", shard, ".weight"),
                 {w.table.rows_per_shard, w.table.dim}, Cat::kPleTable, DType::kF8E4M3));
    }
    const auto hc = t.hc_hidden_size();
    IGNIS_RETURN_IF_ERROR(tensor(w.key_proj, p + "key_proj.weight", {hc, t.ple_embed_dim}, c));
    IGNIS_RETURN_IF_ERROR(
        tensor(w.value_proj, p + "value_proj.weight", {t.hidden_size, t.ple_embed_dim}, c));
    IGNIS_RETURN_IF_ERROR(tensor(w.norm_key, p + "norm_key.weight", {hc}, c));
    IGNIS_RETURN_IF_ERROR(tensor(w.norm_query, p + "norm_query.weight", {hc}, c));
    IGNIS_RETURN_IF_ERROR(tensor(w.norm_conv, p + "norm_conv.weight", {hc}, c));
    return tensor(w.conv1d, p + "conv1d.weight", {hc, 1, t.ple_conv_kernel_size}, c);
  }
};

bool skip_tensor(std::string_view name, Qwen4BindReport& report) {
  if (name.starts_with(kQwen4WeightFilter.skip_prefixes[0])) {
    ++report.skipped_vision;
    return true;
  }
  if (name.starts_with(kQwen4WeightFilter.skip_prefixes[1])) {
    ++report.skipped_mtp;
    return true;
  }
  return false;
}

bool has_module(const std::set<std::string_view>& modules, std::string_view module) {
  for (;;) {
    if (modules.find(module) != modules.end()) return true;
    const auto separator = module.rfind('.');
    if (separator == std::string_view::npos) return false;
    module.remove_suffix(module.size() - separator);
  }
}

}  // namespace

Status detail::visit_qwen4_manifest(const Qwen4Config& cfg, Qwen4Weights& weights,
                                    const Qwen4TensorVisitor& visit) {
  const auto& t = cfg.text;
  const Manifest manifest{visit};
  IGNIS_RETURN_IF_ERROR(manifest.tensor(weights.embed_tokens,
                                        str_cat(kTextPrefix, "embed_tokens.weight"),
                                        {t.vocab_size, t.hidden_size}, Cat::kEmbed));
  IGNIS_RETURN_IF_ERROR(manifest.tensor(weights.lm_head, "lm_head.weight",
                                        {t.vocab_size, t.hidden_size}, Cat::kLmHead));
  IGNIS_RETURN_IF_ERROR(manifest.hyper(weights.final_mixer, t,
                                       str_cat(kTextPrefix, "hyper_connection_mixer."), false));
  for (int32_t i = 0; i < t.num_hidden_layers; ++i) {
    auto& layer = weights.layers.emplace_back();
    layer.kind = t.layer_types[static_cast<size_t>(i)];
    const auto prefix = str_cat(kTextPrefix, "layers.", i, ".");
    IGNIS_RETURN_IF_ERROR(
        manifest.hyper(layer.attn_hc, t, prefix + "attn_hyper_connection.", true));
    IGNIS_RETURN_IF_ERROR(manifest.hyper(layer.mlp_hc, t, prefix + "mlp_hyper_connection.", true));
    if (layer.kind == Qwen4LayerKind::kLinearAttention) {
      IGNIS_RETURN_IF_ERROR(manifest.linear(layer.linear.emplace(), t, prefix + "linear_attn."));
    } else {
      IGNIS_RETURN_IF_ERROR(manifest.attention(layer.attn.emplace(), t, prefix + "self_attn."));
    }
    IGNIS_RETURN_IF_ERROR(manifest.moe(layer.mlp, cfg, prefix + "mlp."));
    if (const auto index = t.ple_index_for_layer(i)) {
      IGNIS_RETURN_IF_ERROR(manifest.ple(layer.ple.emplace(), t, *index, prefix + "ple."));
    }
  }
  return {};
}

Result<Qwen4Weights> Qwen4Weights::bind(const Qwen4Config& cfg,
                                        std::shared_ptr<const WeightStore> store) {
  IGNIS_RETURN_IF_ERROR(cfg.text.validate());
  IGNIS_RETURN_IF_ERROR(cfg.quant.validate());
  if (!store || !cfg.quant.present || cfg.text.attention_bias || cfg.text.tie_word_embeddings) {
    return invalid_argument(
        "expected a Qwen4 weight store with FP8 quantization, no attention bias, and untied "
        "embeddings");
  }
  Qwen4Weights weights;
  weights.store = std::move(store);
  std::set<std::string, std::less<>> pending;
  for (auto& name : weights.store->names()) {
    if (!skip_tensor(name, weights.report)) pending.insert(std::move(name));
  }
  for (const auto& name : weights.store->skipped_names()) {
    if (!skip_tensor(name, weights.report))
      return invalid_argument(str_cat("unexpected filtered tensor ", name));
  }

  // Each expert uses six tensors. Reject impossible dimensions before allocating expert vectors.
  const auto& t = cfg.text;
  if (static_cast<uint64_t>(t.num_experts) > pending.size() / 6 / t.num_hidden_layers ||
      (!t.ple_layer_ids.empty() && static_cast<uint64_t>(t.split_ngram_parts) > pending.size())) {
    return invalid_argument(
        "checkpoint has too few tensors for the configured Qwen4 experts or PLE shards");
  }

  const std::set<std::string_view> excluded(cfg.quant.modules_to_not_convert.begin(),
                                            cfg.quant.modules_to_not_convert.end());
  const std::set<std::string_view> converted(cfg.quant.modules_to_convert.begin(),
                                             cfg.quant.modules_to_convert.end());
  const auto check_fp8_placement = [&](std::string_view name, Cat category, DType expected_dtype,
                                       DType observed_dtype,
                                       std::string_view expected_desc) -> Status {
    if (!name.ends_with(".weight")) return {};
    const auto module = name.substr(0, name.size() - std::string_view(".weight").size());
    constexpr auto ple_module = "ple.ple_embedding.ngram_embedding";
    const bool fp8 = observed_dtype == DType::kF8E4M3;
    const bool ple_shard = category == Cat::kPleTable;
    const bool excluded_module =
        has_module(excluded, module) || (ple_shard && has_module(excluded, ple_module));
    const bool converted_module =
        has_module(converted, module) || (ple_shard && has_module(converted, ple_module));
    if ((excluded_module && observed_dtype != DType::kBF16) || (converted_module && !fp8) ||
        (fp8 != (expected_dtype == DType::kF8E4M3))) {
      return data_loss(str_cat(name, ": FP8 placement conflict, expected ", expected_desc,
                               ", got ", dtype_name(observed_dtype)));
    }
    return {};
  };

  // Preflight stored PLE buffer and shard dimensions before recomputing PLE tables or searching
  // primes, so a mismatched config fails immediately without large allocations or work.
  const auto preflight_i64_1d = [&](const std::string& name, int64_t expected_len) -> Status {
    const auto expected = str_cat("I64 [", expected_len, "]");
    auto tensor = weights.store->get(name);
    if (!tensor.ok()) return invalid_argument(str_cat(name, ": missing, expected ", expected));
    if (tensor->dtype() != DType::kI64 || tensor->rank() != 1 || tensor->dim(0) != expected_len) {
      return invalid_argument(str_cat(name, ": expected ", expected, ", got ",
                                      dtype_name(tensor->dtype()), " ",
                                      tensor->shape().to_string()));
    }
    return {};
  };
  for (int32_t i = 0; i < t.num_hidden_layers; ++i) {
    if (!t.ple_index_for_layer(i)) continue;
    const auto embedding = str_cat(kTextPrefix, "layers.", i, ".ple.ple_embedding.");
    IGNIS_RETURN_IF_ERROR(preflight_i64_1d(embedding + "layer_multipliers", t.ngram_size));
    IGNIS_RETURN_IF_ERROR(preflight_i64_1d(embedding + "ngram_heads_vocab_sizes", t.ngram_heads()));
    IGNIS_RETURN_IF_ERROR(preflight_i64_1d(embedding + "ngram_heads_offsets", t.ngram_heads()));
    const auto shard0_name = embedding + "ngram_embedding.shard_0.weight";
    auto shard0 = weights.store->get(shard0_name);
    if (!shard0.ok()) {
      return invalid_argument(str_cat(shard0_name, ": missing, expected F8_E4M3"));
    }
    IGNIS_RETURN_IF_ERROR(check_fp8_placement(shard0_name, Cat::kPleTable, DType::kF8E4M3,
                                              shard0->dtype(), "F8_E4M3"));
    if (shard0->rank() != 2 || shard0->dim(0) <= 0 || shard0->dim(1) != t.ple_head_dim()) {
      return invalid_argument(str_cat(shard0_name, ": incompatible PLE shard shape ",
                                      dtype_name(shard0->dtype()), " ",
                                      shard0->shape().to_string()));
    }
    uint64_t total_rows = 0;
    if (__builtin_mul_overflow(static_cast<uint64_t>(shard0->dim(0)),
                               static_cast<uint64_t>(t.split_ngram_parts), &total_rows) ||
        static_cast<uint64_t>(t.ngram_vocab_size_base) >
            total_rows / static_cast<uint64_t>(t.ngram_heads())) {
      return invalid_argument(str_cat(shard0_name, ": configured PLE base exceeds shard rows"));
    }
  }
  const auto bind_tensor = [&](const Qwen4TensorSpec& spec, TensorView& view) -> Status {
    const auto expected = str_cat(dtype_name(spec.dtype), " ", spec.shape.to_string());
    auto tensor = weights.store->get(spec.name);
    if (!tensor.ok()) {
      const auto message = str_cat(spec.name, ": missing, expected ", expected);
      return spec.category == Cat::kRoutedExpertScales ? data_loss(message)
                                                       : invalid_argument(message);
    }
    const std::string_view name = spec.name;
    IGNIS_RETURN_IF_ERROR(
        check_fp8_placement(name, spec.category, spec.dtype, tensor->dtype(), expected));
    if (tensor->dtype() != spec.dtype || tensor->shape() != spec.shape) {
      return invalid_argument(str_cat(name, ": expected ", expected, ", got ",
                                      dtype_name(tensor->dtype()), " ",
                                      tensor->shape().to_string()));
    }
    if (!spec.i64_values.empty()) {
      if (name.ends_with(".layer_multipliers")) {
        const auto* values = tensor->data_as<int64_t>();
        for (int64_t j = 0; j < tensor->dim(0); ++j) {
          if (values[j] <= 0 || values[j] > INT64_MAX / t.vocab_size) {
            return data_loss(str_cat(name, "[", j, "]: Qwen4 PLE multiplier out of range"));
          }
        }
      } else if (name.ends_with(".ngram_heads_vocab_sizes")) {
        const auto* values = tensor->data_as<int64_t>();
        for (int64_t j = 0; j < tensor->dim(0); ++j) {
          if (values[j] <= 0) {
            return data_loss(str_cat(name, "[", j, "]: nonpositive Qwen4 PLE hash modulus"));
          }
        }
      }
      IGNIS_RETURN_IF_ERROR(detail::verify_ple_buffer(name, *tensor, spec.i64_values));
    }
    view = *tensor;
    pending.erase(spec.name);
    ++weights.report.bound;
    weights.report.bytes[static_cast<size_t>(spec.category)] += view.nbytes();
    return {};
  };
  IGNIS_RETURN_IF_ERROR(detail::visit_qwen4_manifest(cfg, weights, bind_tensor));
  if (!pending.empty())
    return invalid_argument(str_cat("unexpected Qwen4 tensor ", *pending.begin()));
  return weights;
}

}  // namespace ignis
