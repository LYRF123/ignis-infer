#pragma once

#include <filesystem>
#include "ignis/core/dtype.h"

namespace ignis {

// synthetic.h
enum class TinyArch : uint8_t { kLlama, kQwen2, kQwen3, kQwen4 };
struct TinyModelOptions { TinyArch arch = TinyArch::kQwen2; DType weight_dtype = DType::kF32;
                          uint64_t seed = 0x1915; bool sharded = false; };
// Writes config.json, model.safetensors (or 2 shards + model.safetensors.index.json), tokenizer.json.
Status write_tiny_model(const std::filesystem::path& dir, const TinyModelOptions& opts);
// Dims: H=64 Hq=4 Hkv=2 D=16 (qwen3: D=32) I=96 layers=2 V=320 max_pos=256 eps=1e-6.
//  llama: rope llama3 {factor 8, low 1, high 4, orig 32}, theta 10000, tie=false
//  qwen2: qkv_bias, theta 1e6, tie=true (no lm_head tensor written)
//  qwen3: qk_norm, head_dim 32, tie=false
// Weights: splitmix64-seeded uniform; linear ±0.15, embed ±0.5, norm 1±0.1, bias ±0.1.
// Tokenizer: 256 byte tokens (id = byte), ≥16 merges (ids 256..), QWEN2 pattern, normalizer null,
//            added special "<|endoftext|>" id 319 = eos_token_id.

struct TinyQwen4Options {
  uint64_t seed = 0x1915;
  int32_t linear_conv_kernel_dim = 4;
};
// Writes the three-shard FP8 checkpoint, index, config, and compatible tokenizer.
Status write_tiny_qwen4_model(const std::filesystem::path& dir, const TinyQwen4Options& opts = {});

}  // namespace ignis
