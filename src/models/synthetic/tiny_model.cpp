#include "ignis/models/synthetic.h"

#include "ignis/models/safetensors.h"
#include "models/synthetic/tiny_artifacts.h"
#include "models/tokenizer/byte_level.h"
#include "models/tokenizer/pretokenizer.h"

namespace ignis {
namespace {
using nlohmann::json;

uint64_t mix(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

}  // namespace

namespace detail {

Status write_synthetic_json(const std::filesystem::path& path, const json& document) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  if (!file) return io_error(str_cat("cannot create ", path.string()));
  file << document.dump(2) << '\n';
  file.close();
  return file ? Status() : io_error(str_cat("cannot write ", path.string()));
}

json build_synthetic_tokenizer(bool qwen4) {
  json vocab = json::object();
  for (size_t b = 0; b < detail::kByteCodepoints.size(); ++b) {
    const auto cp = detail::kByteCodepoints[b];
    std::string token;
    if (cp < 0x80) {
      token += static_cast<char>(cp);
    } else {
      token += static_cast<char>(0xc0 | (cp >> 6));
      token += static_cast<char>(0x80 | (cp & 63));
    }
    vocab[token] = b;
  }
  json merges = json::array();
  int id = 256;
  for (const std::string_view token : {"he", "hel", "hell", "hello", "wo", "wor", "worl",
                                       "world", "th", "the", "in", "ing", "an", "and", "st", "str"}) {
    vocab[std::string(token)] = id++;
    merges.push_back({token.substr(0, token.size() - 1), token.substr(token.size() - 1)});
  }
  for (char left = 'a'; left <= 'z' && id < 319; ++left) {
    for (char right = 'a'; right <= 'z' && id < 319; ++right) {
      const std::string token{left, right};
      if (!vocab.contains(token)) {
        vocab[token] = id++;
        merges.push_back({token.substr(0, 1), token.substr(1)});
      }
    }
  }
  const json bytes = {{"type", "ByteLevel"}, {"add_prefix_space", false},
                      {"trim_offsets", !qwen4}, {"use_regex", false}};
  const json split = {{"type", "Split"}, {"pattern", {{"Regex", qwen4 ? kQwen4Pattern : kQwenPattern}}},
                      {"behavior", "Isolated"}, {"invert", false}};
  json tokenizer = {{"version", "1.0"}, {"normalizer", nullptr}, {"post_processor", nullptr},
          {"pre_tokenizer", {{"type", "Sequence"}, {"pretokenizers", {split, bytes}}}},
          {"decoder", bytes},
          {"added_tokens", json::array({{{"id", 319}, {"content", "<|endoftext|>"},
                                         {"special", true}, {"normalized", false},
                                         {"lstrip", false}, {"rstrip", false}, {"single_word", false}}})},
          {"model", {{"type", "BPE"}, {"dropout", nullptr}, {"unk_token", nullptr},
                     {"byte_fallback", false}, {"continuing_subword_prefix", nullptr},
                     {"end_of_word_suffix", nullptr}, {"vocab", std::move(vocab)},
                     {"merges", std::move(merges)}}}};
  if (qwen4) {
    tokenizer["post_processor"] = bytes;
    tokenizer["model"]["ignore_merges"] = true;
  }
  return tokenizer;
}

}  // namespace detail

Status write_tiny_model(const std::filesystem::path& dir, const TinyModelOptions& opts) {
  if (opts.arch == TinyArch::kQwen4) return write_tiny_qwen4_model(dir, {opts.seed});
  if (opts.weight_dtype != DType::kF32 && opts.weight_dtype != DType::kBF16 &&
      opts.weight_dtype != DType::kF16) return unimplemented("tiny weight dtype");
  const bool llama = opts.arch == TinyArch::kLlama;
  const bool qwen2 = opts.arch == TinyArch::kQwen2;
  const bool qwen3 = opts.arch == TinyArch::kQwen3;
  if (!llama && !qwen2 && !qwen3) return invalid_argument("invalid tiny architecture");
  const auto type = llama ? "llama" : (qwen2 ? "qwen2" : "qwen3");
  constexpr int64_t h = 64, hq = 4, hkv = 2, intermediate = 96, layers = 2, vocab = 320;
  const int64_t d = qwen3 ? 32 : 16;
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) return io_error(str_cat(dir.string(), ": ", ec.message()));
  try {
    json config = {{"model_type", type}, {"hidden_size", h}, {"num_attention_heads", hq},
        {"num_key_value_heads", hkv}, {"head_dim", d}, {"intermediate_size", intermediate},
        {"num_hidden_layers", layers}, {"vocab_size", vocab}, {"max_position_embeddings", 256},
        {"rms_norm_eps", 1e-6}, {"hidden_act", "silu"}, {"eos_token_id", 319},
        {"rope_theta", qwen2 ? 1e6 : 10000.0}, {"tie_word_embeddings", qwen2},
        {"attention_bias", qwen2}, {"dtype", dtype_name(opts.weight_dtype)}};
    if (llama) {
      config["rope_scaling"] = {{"rope_type", "llama3"}, {"factor", 8.0},
          {"low_freq_factor", 1.0}, {"high_freq_factor", 4.0}, {"original_max_position_embeddings", 32}};
    }

    std::array<SafetensorsWriter, 2> writers;
    const std::array<std::string_view, 2> shard_names = {
        "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"};
    json weight_map = json::object();
    uint64_t rng = opts.seed;
    const auto add = [&](int shard, std::string name, Shape shape, float radius,
                         float center = 0.0f) -> Status {
      if (!opts.sharded) shard = 0;
      std::vector<float> weights(static_cast<size_t>(shape.numel()));
      for (auto& value : weights) {
        rng = mix(rng);
        const auto unit = static_cast<double>(rng >> 11) * 0x1p-53;
        value = static_cast<float>(center + (2 * unit - 1) * radius);
      }
      std::vector<std::byte> bytes(weights.size() * dtype_size(opts.weight_dtype));
      IGNIS_RETURN_IF_ERROR(convert_from_f32(weights.data(), opts.weight_dtype, bytes.data(), weights.size()));
      if (opts.sharded) weight_map[name] = shard_names[shard];
      return writers[shard].add(std::move(name), opts.weight_dtype, shape, bytes);
    };

    IGNIS_RETURN_IF_ERROR(add(0, "model.embed_tokens.weight", {vocab, h}, 0.5f));
    for (int layer = 0; layer < layers; ++layer) {
      const auto prefix = str_cat("model.layers.", layer, ".");
      const auto weight = [&](const char* suffix, Shape shape, float radius, float center = 0.0f) {
        return add(layer, prefix + suffix, shape, radius, center);
      };
      IGNIS_RETURN_IF_ERROR(weight("input_layernorm.weight", {h}, 0.1f, 1.0f));
      IGNIS_RETURN_IF_ERROR(weight("post_attention_layernorm.weight", {h}, 0.1f, 1.0f));
      IGNIS_RETURN_IF_ERROR(weight("self_attn.q_proj.weight", {hq * d, h}, 0.15f));
      IGNIS_RETURN_IF_ERROR(weight("self_attn.k_proj.weight", {hkv * d, h}, 0.15f));
      IGNIS_RETURN_IF_ERROR(weight("self_attn.v_proj.weight", {hkv * d, h}, 0.15f));
      IGNIS_RETURN_IF_ERROR(weight("self_attn.o_proj.weight", {h, hq * d}, 0.15f));
      if (qwen2) {
        IGNIS_RETURN_IF_ERROR(weight("self_attn.q_proj.bias", {hq * d}, 0.1f));
        IGNIS_RETURN_IF_ERROR(weight("self_attn.k_proj.bias", {hkv * d}, 0.1f));
        IGNIS_RETURN_IF_ERROR(weight("self_attn.v_proj.bias", {hkv * d}, 0.1f));
      }
      if (qwen3) {
        IGNIS_RETURN_IF_ERROR(weight("self_attn.q_norm.weight", {d}, 0.1f, 1.0f));
        IGNIS_RETURN_IF_ERROR(weight("self_attn.k_norm.weight", {d}, 0.1f, 1.0f));
      }
      IGNIS_RETURN_IF_ERROR(weight("mlp.gate_proj.weight", {intermediate, h}, 0.15f));
      IGNIS_RETURN_IF_ERROR(weight("mlp.up_proj.weight", {intermediate, h}, 0.15f));
      IGNIS_RETURN_IF_ERROR(weight("mlp.down_proj.weight", {h, intermediate}, 0.15f));
    }
    IGNIS_RETURN_IF_ERROR(add(1, "model.norm.weight", {h}, 0.1f, 1.0f));
    if (!qwen2) IGNIS_RETURN_IF_ERROR(add(1, "lm_head.weight", {vocab, h}, 0.15f));

    IGNIS_RETURN_IF_ERROR(detail::write_synthetic_json(dir / "config.json", config));
    IGNIS_RETURN_IF_ERROR(detail::write_synthetic_json(dir / "tokenizer.json", detail::build_synthetic_tokenizer(false)));
    const auto index = dir / "model.safetensors.index.json";
    if (opts.sharded) {
      for (size_t i = 0; i < writers.size(); ++i) {
        writers[i].set_metadata("format", "pt");
        IGNIS_RETURN_IF_ERROR(writers[i].write(dir / shard_names[i]));
      }
      return detail::write_synthetic_json(index, {{"weight_map", std::move(weight_map)}});
    }
    writers[0].set_metadata("format", "pt");
    IGNIS_RETURN_IF_ERROR(writers[0].write(dir / "model.safetensors"));
    std::filesystem::remove(index, ec);
    if (ec) return io_error(str_cat(index.string(), ": ", ec.message()));
    return {};
  } catch (const json::exception& e) {
    return invalid_argument(str_cat(dir.string(), ": ", e.what()));
  }
}

}  // namespace ignis
