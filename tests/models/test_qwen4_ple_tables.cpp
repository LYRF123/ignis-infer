#include "ignis/models/synthetic.h"
#include "models/qwen4/ple_tables.h"
#include "support/test_env.h"

namespace ignis::test {
namespace {

TEST(Qwen4PleTables, RealConstants) {
  const auto cfg =
      Qwen4Config::from_file(std::filesystem::path(IGNIS_QWEN4_TEST_DATA) / "config.json");
  ASSERT_TRUE(cfg.ok()) << cfg.status();
  const auto result = detail::compute_ple_tables(cfg->text, 0);
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(result->multipliers,
            (std::vector<int64_t>{23703573157769, 20109073645365, 8052911324071}));
  EXPECT_EQ(result->vocab_sizes,
            (std::vector<int64_t>{10000019, 10000079, 10000103, 10000121, 10000139, 10000141,
                                  10000169, 10000189, 10000223, 10000229, 10000247, 10000253,
                                  10000261, 10000271, 10000303, 10000339}));
  EXPECT_EQ(result->offsets,
            (std::vector<int64_t>{0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602,
                                  70000771, 80000960, 90001183, 100001412, 110001659, 120001912,
                                  130002173, 140002444, 150002747}));
  EXPECT_EQ(result->padded_rows, 160003584);
  EXPECT_EQ(result->rows_per_shard, 1250028);
}

TEST(Qwen4PleTables, TinyConstantsAndShardDivisibility) {
  ScopedTempDir dir;
  ASSERT_TRUE(write_tiny_qwen4_model(dir.path()).ok());
  auto cfg = Qwen4Config::from_file(dir.path() / "config.json");
  ASSERT_TRUE(cfg.ok()) << cfg.status();
  const auto result = detail::compute_ple_tables(cfg->text, 0);
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(result->multipliers,
            (std::vector<int64_t>{25912437101140037, 21043097849633001, 26491075874708125}));
  EXPECT_EQ(result->vocab_sizes, (std::vector<int64_t>{1009, 1013, 1019, 1021}));
  EXPECT_EQ(result->offsets, (std::vector<int64_t>{0, 1009, 2022, 3041}));
  EXPECT_EQ(result->padded_rows, 4096);
  EXPECT_EQ(result->rows_per_shard, 1024);
  EXPECT_EQ(detail::compute_ple_tables(cfg->text, 1).status().code(), StatusCode::kOutOfRange);
  cfg->text.split_ngram_parts = 3;
  EXPECT_EQ(detail::compute_ple_tables(cfg->text, 0).status().code(), StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace ignis::test
