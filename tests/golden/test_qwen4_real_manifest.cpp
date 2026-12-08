#include <cstdlib>

#include "ignis/models/qwen4_weights.h"
#include "support/test_env.h"

namespace ignis::test {
namespace {

TEST(Qwen4RealManifest, BindsCheckpointAndReconcilesEveryByteCategory) {
  const char* model = std::getenv("IGNIS_QWEN4_DIR");
  if (!model || !*model) {
    if (std::getenv("IGNIS_REQUIRE_QWEN4")) FAIL() << "Set IGNIS_QWEN4_DIR for M1 acceptance";
    GTEST_SKIP() << "Set IGNIS_QWEN4_DIR to a local Qwen4-35B-A3B-FP8 checkpoint";
  }
  const std::filesystem::path dir(model);
  const auto cfg = Qwen4Config::from_file(dir / "config.json");
  ASSERT_TRUE(cfg.ok()) << cfg.status();
  const auto store = WeightStore::open_dir(dir, kQwen4WeightFilter);
  ASSERT_TRUE(store.ok()) << store.status();
  const auto bound = Qwen4Weights::bind(*cfg, *store);
  ASSERT_TRUE(bound.ok()) << bound.status();
  EXPECT_EQ(bound->report.bound, 62463);
  EXPECT_EQ(bound->report.skipped_vision, 333);
  EXPECT_EQ(bound->report.skipped_mtp, 1565);

  size_t linear = 0, indexed = 0, expert_projections = 0;
  for (const auto& layer : bound->layers) {
    linear += layer.linear.has_value();
    indexed += layer.attn.has_value();
    expert_projections += layer.mlp.gate.size() + layer.mlp.up.size() + layer.mlp.down.size();
  }
  EXPECT_EQ(linear, 30u);
  EXPECT_EQ(indexed, 10u);
  EXPECT_EQ(expert_projections, 30720u);
  ASSERT_TRUE(bound->layers.at(1).ple);
  EXPECT_EQ(bound->layers.at(1).ple->table.shards.size(), 128u);
  EXPECT_EQ(bound->layers.at(1).ple->table.scale, 0.005126953125f);

  // Checkpoint config and safetensors layouts from the M1 spec, §§1.2 and 4.
  constexpr std::array<uint64_t, kQwen4ByteCategoryNames.size()> expected{
      32212254720ULL, 7864320,   2023107840, 545269760,  26219520,       251822080,
      41943040,       686047232, 1017118720, 1017118720, 20480458752ULL, 42058010};
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(bound->report.bytes[i], expected[i]) << kQwen4ByteCategoryNames[i];
  }
}

}  // namespace
}  // namespace ignis::test
