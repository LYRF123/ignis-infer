#include <cstring>
#include <limits>

#include "ignis/models/qwen4_weights.h"
#include "ignis/models/synthetic.h"
#include "support/test_env.h"

namespace ignis::test {
namespace {

constexpr std::string_view kExpert = "model.language_model.layers.0.mlp.experts.0.gate_proj";
constexpr std::string_view kPle = "model.language_model.layers.1.ple.ple_embedding.";

TEST(Qwen4Weights, BindsTinyModelAndReturnsMappedRowsAcrossShards) {
  ScopedTempDir dir;
  ASSERT_TRUE(write_tiny_qwen4_model(dir.path()).ok());
  const auto cfg = Qwen4Config::from_file(dir.path() / "config.json");
  ASSERT_TRUE(cfg.ok()) << cfg.status();
  const auto store = WeightStore::open_dir(dir.path(), kQwen4WeightFilter);
  ASSERT_TRUE(store.ok()) << store.status();
  EXPECT_EQ((*store)->num_skipped(), 4u);
  EXPECT_EQ((*store)->num_aligned_copies(), 0u);
  EXPECT_FALSE((*store)->contains("model.visual.patch_embed.proj.weight"));
  const auto weights = Qwen4Weights::bind(*cfg, *store);
  ASSERT_TRUE(weights.ok()) << weights.status();
  EXPECT_EQ(weights->report.bound, 299);
  EXPECT_EQ(weights->report.skipped_vision, 2);
  EXPECT_EQ(weights->report.skipped_mtp, 2);
  EXPECT_EQ(weights->report.bytes[static_cast<size_t>(Qwen4ByteCategory::kPleTable)], 65536u);
  ASSERT_EQ(weights->layers.size(), 4u);
  const auto& gate = weights->layers[0].mlp.gate[0];
  EXPECT_EQ(gate.q.data(), (*store)->get(str_cat(kExpert, ".weight"))->data());
  EXPECT_EQ(gate.q.dtype(), DType::kF8E4M3);
  EXPECT_EQ(gate.scale_inv.shape(), (Shape{2, 4}));
  EXPECT_EQ(weights->layers[0].mlp.down[0].scale_inv.shape(), (Shape{4, 2}));
  EXPECT_FALSE(weights->final_mixer.inject.defined());

  ASSERT_TRUE(weights->layers[1].ple);
  const auto& table = weights->layers[1].ple->table;
  ASSERT_EQ(table.shards.size(), 4u);
  EXPECT_EQ(table.scale, 0x1p-7f);
  for (size_t i = 0; i < table.shards.size(); ++i) {
    const auto shard = (*store)->get(str_cat(kPle, "ngram_embedding.shard_", i, ".weight"));
    ASSERT_TRUE(shard.ok()) << shard.status();
    EXPECT_EQ(shard->data(), table.shards[i].data());
    const auto* data = static_cast<const uint8_t*>(shard->data());
    const int64_t first = static_cast<int64_t>(i) * 1024;
    EXPECT_EQ(table.row_ptr(first).value(), data);
    EXPECT_EQ(table.row_ptr(first + 1023).value(), data + 1023 * 16);
  }
  EXPECT_EQ(table.row_ptr(-1).status().code(), StatusCode::kOutOfRange);
  EXPECT_EQ(table.row_ptr(4096).status().code(), StatusCode::kOutOfRange);
}

enum class Corruption { kMissing, kShape, kExtra, kI64, kDType, kZeroScale, kNanPleScale };
struct InvalidTensor {
  std::string name;
  Corruption corruption;
  StatusCode status;
};

class Qwen4WeightsCorruption : public testing::TestWithParam<InvalidTensor> {};

TEST_P(Qwen4WeightsCorruption, RejectsSingleCorruptionWithTensorName) {
  ScopedTempDir source, changed;
  ASSERT_TRUE(write_tiny_qwen4_model(source.path()).ok());
  const auto cfg = Qwen4Config::from_file(source.path() / "config.json");
  ASSERT_TRUE(cfg.ok()) << cfg.status();
  const auto store = WeightStore::open_dir(source.path(), kQwen4WeightFilter);
  ASSERT_TRUE(store.ok()) << store.status();

  const auto& corrupt = GetParam();
  SafetensorsWriter writer;
  for (const auto& name : (*store)->names()) {
    const auto tensor = (*store)->get(name).value();
    auto shape = tensor.shape();
    auto dtype = tensor.dtype();
    const auto original = std::span(static_cast<const std::byte*>(tensor.data()), tensor.nbytes());
    if (name != corrupt.name) {
      ASSERT_TRUE(writer.add(name, dtype, shape, original).ok());
      continue;
    }
    if (corrupt.corruption == Corruption::kMissing) continue;
    if (corrupt.corruption == Corruption::kShape) shape = {shape.dim(1), shape.dim(0)};
    if (corrupt.corruption == Corruption::kDType) dtype = DType::kI16;
    std::vector<std::byte> bytes(original.begin(), original.end());
    if (corrupt.corruption == Corruption::kI64) bytes[0] ^= std::byte{1};
    if (corrupt.corruption == Corruption::kZeroScale) {
      std::memset(bytes.data(), 0, sizeof(float));
    }
    if (corrupt.corruption == Corruption::kNanPleScale) {
      const auto nan_bits = f32_to_bf16_bits(std::numeric_limits<float>::quiet_NaN());
      std::memcpy(bytes.data(), &nan_bits, sizeof(nan_bits));
    }
    ASSERT_TRUE(writer.add(name, dtype, shape, bytes).ok());
  }
  if (corrupt.corruption == Corruption::kExtra) {
    const std::array<std::byte, 2> bytes{};
    ASSERT_TRUE(writer.add(corrupt.name, DType::kBF16, {1}, bytes).ok());
  }
  ASSERT_TRUE(writer.write(changed.path() / "model.safetensors").ok());
  const auto bad_store = WeightStore::open_dir(changed.path(), kQwen4WeightFilter);
  ASSERT_TRUE(bad_store.ok()) << bad_store.status();
  const auto result = Qwen4Weights::bind(*cfg, *bad_store);
  ASSERT_EQ(result.status().code(), corrupt.status) << result.status();
  EXPECT_NE(result.status().message().find(corrupt.name), std::string::npos) << result.status();
}

INSTANTIATE_TEST_SUITE_P(
    Checkpoint, Qwen4WeightsCorruption,
    testing::Values(InvalidTensor{str_cat(kExpert, ".weight_scale_inv"), Corruption::kMissing,
                                  StatusCode::kDataLoss},
                    InvalidTensor{str_cat(kExpert, ".weight_scale_inv"), Corruption::kShape,
                                  StatusCode::kInvalidArgument},
                    InvalidTensor{"model.language_model.norm.weight", Corruption::kExtra,
                                  StatusCode::kInvalidArgument},
                    InvalidTensor{str_cat(kPle, "ngram_embedding.shard_2.weight"),
                                  Corruption::kShape, StatusCode::kInvalidArgument},
                    InvalidTensor{str_cat(kPle, "layer_multipliers"), Corruption::kI64,
                                  StatusCode::kDataLoss},
                    InvalidTensor{str_cat(kPle, "ngram_heads_offsets"), Corruption::kI64,
                                  StatusCode::kDataLoss},
                    InvalidTensor{str_cat(kPle, "ngram_heads_vocab_sizes"), Corruption::kI64,
                                  StatusCode::kDataLoss},
                    InvalidTensor{"model.language_model.layers.0.linear_attn.norm.weight",
                                  Corruption::kDType, StatusCode::kInvalidArgument},
                    InvalidTensor{str_cat(kExpert, ".weight_scale_inv"), Corruption::kZeroScale,
                                  StatusCode::kDataLoss},
                    InvalidTensor{str_cat(kPle, "ngram_embedding.weight_scale"),
                                  Corruption::kNanPleScale, StatusCode::kDataLoss}));

TEST(Qwen4Weights, RejectsFp8InAnExcludedModule) {
  ScopedTempDir dir;
  ASSERT_TRUE(write_tiny_qwen4_model(dir.path()).ok());
  auto cfg = Qwen4Config::from_file(dir.path() / "config.json");
  ASSERT_TRUE(cfg.ok()) << cfg.status();
  const auto store = WeightStore::open_dir(dir.path(), kQwen4WeightFilter);
  ASSERT_TRUE(store.ok()) << store.status();
  cfg->quant.modules_to_not_convert.emplace_back(kExpert);
  const auto result = Qwen4Weights::bind(*cfg, *store);
  ASSERT_EQ(result.status().code(), StatusCode::kDataLoss) << result.status();
  EXPECT_NE(result.status().message().find(kExpert), std::string::npos);
}

TEST(Qwen4Weights, PreflightsPleDimensionsBeforeRecomputingTables) {
  ScopedTempDir dir;
  ASSERT_TRUE(write_tiny_qwen4_model(dir.path()).ok());
  const auto base_cfg = Qwen4Config::from_file(dir.path() / "config.json");
  ASSERT_TRUE(base_cfg.ok()) << base_cfg.status();
  const auto store = WeightStore::open_dir(dir.path(), kQwen4WeightFilter);
  ASSERT_TRUE(store.ok()) << store.status();

  // Huge ngram_size disagrees with the tiny checkpoint's stored layer_multipliers shape.
  auto bad_ngram = *base_cfg;
  bad_ngram.text.ngram_size = 1'000'000;
  bad_ngram.text.heads_per_ngram = 1;
  bad_ngram.text.ple_embed_dim = bad_ngram.text.ngram_heads();
  const auto ngram_res = Qwen4Weights::bind(bad_ngram, *store);
  ASSERT_EQ(ngram_res.status().code(), StatusCode::kInvalidArgument) << ngram_res.status();
  EXPECT_NE(ngram_res.status().message().find("layer_multipliers"), std::string::npos);

  // Huge prime base agrees on buffer shapes [3]/[4] but exceeds the checkpoint's shard row count.
  auto bad_base = *base_cfg;
  bad_base.text.ngram_vocab_size_base = 2'000'000'000;
  const auto base_res = Qwen4Weights::bind(bad_base, *store);
  ASSERT_EQ(base_res.status().code(), StatusCode::kInvalidArgument) << base_res.status();
  EXPECT_NE(base_res.status().message().find("shard_0.weight"), std::string::npos);

  // Changing shard_0.weight to BF16 [1024, 8] (same byte size, wrong dtype + shape) must preserve
  // FP8 placement conflict precedence (kDataLoss) over shape mismatch (kInvalidArgument).
  ScopedTempDir changed;
  const auto shard0_name = str_cat(kPle, "ngram_embedding.shard_0.weight");
  SafetensorsWriter writer;
  for (const auto& name : (*store)->names()) {
    const auto tensor = (*store)->get(name).value();
    const auto bytes = std::span(static_cast<const std::byte*>(tensor.data()), tensor.nbytes());
    if (name == shard0_name) {
      ASSERT_TRUE(writer.add(name, DType::kBF16, {1024, 8}, bytes).ok());
    } else {
      ASSERT_TRUE(writer.add(name, tensor.dtype(), tensor.shape(), bytes).ok());
    }
  }
  ASSERT_TRUE(writer.write(changed.path() / "model.safetensors").ok());
  const auto bad_store = WeightStore::open_dir(changed.path(), kQwen4WeightFilter);
  ASSERT_TRUE(bad_store.ok()) << bad_store.status();
  const auto placement_res = Qwen4Weights::bind(*base_cfg, *bad_store);
  ASSERT_EQ(placement_res.status().code(), StatusCode::kDataLoss) << placement_res.status();
  EXPECT_NE(placement_res.status().message().find(shard0_name), std::string::npos);
}

}  // namespace
}  // namespace ignis::test
