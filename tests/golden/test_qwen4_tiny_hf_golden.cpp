#include <iostream>

#include "golden/qwen4_golden_utils.h"
#include "ignis/backend/cpu_ref_backend.h"

namespace ignis::test {
namespace {

class Qwen4TinyHfGolden : public testing::Test {
 protected:
  void SetUp() override {
    const auto base = std::filesystem::path(IGNIS_QWEN4_TEST_DATA) / "tiny_hf_golden";
    const auto tensor_file = base.string() + ".safetensors";
    if (!std::filesystem::is_regular_file(tensor_file) ||
        !std::filesystem::is_regular_file(base.string() + ".json")) {
      if (env_enabled("IGNIS_REQUIRE_QWEN4_M2") || env_enabled("IGNIS_REQUIRE_QWEN4")) {
        FAIL() << "Missing committed Qwen4 tiny golden and provenance under " << base;
      }
      GTEST_SKIP() << "Qwen4 tiny HF golden has not been provisioned";
    }
    auto file = SafetensorsFile::open(tensor_file);
    ASSERT_TRUE(file.ok()) << file.status();
    golden.emplace(std::move(*file));
    ASSERT_TRUE(write_tiny_qwen4_model(dir.path()).ok());
    auto loaded = Qwen4Model::load_from_dir(dir.path(), backend, {200, 1, 256});
    ASSERT_TRUE(loaded.ok()) << loaded.status();
    model = std::move(*loaded);
  }

  ScopedTempDir dir;
  CpuRefBackend backend{CpuRefOptions{4}};
  std::optional<SafetensorsFile> golden;
  std::unique_ptr<Qwen4Model> model;
};

TEST_F(Qwen4TinyHfGolden, ExactAndStock) {
  auto a = Qwen4Run::create(*model, 3).value();
  const auto prompt_a = tensor_span<int32_t>(named(*golden, "a_", "ids"));
  const auto indices = all_indices(prompt_a.size());
  TraceComparison trace{*golden, "a_", 0, 0, true, true, true, true};
  const auto logits = a.step(prompt_a, indices, trace.trace());
  ASSERT_TRUE(logits.ok()) << logits.status();
  const auto exact = tensor_span<double>(named(*golden, "a_", "exact"));
  const auto stock = tensor_span<double>(named(*golden, "a_", "stock"));
  ASSERT_EQ(exact.size(), logits->size());
  ASSERT_EQ(stock.size(), logits->size());
  const auto error_exact = diff_f64(*logits, exact);
  const auto error_stock = diff_f64(*logits, stock);
  EXPECT_LE(error_exact, 5e-5);
  EXPECT_LE(error_stock, 1.5e-4);

  auto b = Qwen4Run::create(*model, 13).value();
  const auto prompt_b = tensor_span<int32_t>(named(*golden, "b_", "ids"));
  ASSERT_GE(prompt_b.size(), 16u);
  auto last_indices = all_indices(16);
  for (auto& index : last_indices) index += static_cast<int32_t>(prompt_b.size() - 16);
  const auto tail = b.step(prompt_b, last_indices);
  ASSERT_TRUE(tail.ok()) << tail.status();
  const auto expected_tail = tensor_span<double>(named(*golden, "b_", "exact"));
  ASSERT_EQ(tail->size(), expected_tail.size());
  const auto tail_error = diff_f64(*tail, expected_tail);
  EXPECT_LE(tail_error, 5e-5);
  std::cout << "M2_METRIC tiny_exact_max_abs=" << error_exact << " tiny_stock_max_abs=" << error_stock
            << " tiny_tail_max_abs=" << tail_error << " tiny_stream_l2=" << trace.max_relative_l2 << '\n';
}

TEST_F(Qwen4TinyHfGolden, GreedyContinuation) {
  auto run = Qwen4Run::create(*model, 4).value();
  const auto prompt = tensor_span<int32_t>(named(*golden, "a_", "ids"));
  const int32_t last = static_cast<int32_t>(prompt.size() - 1), zero = 0;
  auto logits = run.step(prompt, {&last, 1}).value();
  const auto ids = tensor_span<int32_t>(named(*golden, "decode_", "ids"));
  const auto margins = tensor_span<double>(named(*golden, "decode_", "margins"));
  const auto expected_logits = named(*golden, "decode_", "logits");
  ASSERT_EQ(ids.size(), margins.size());
  size_t checked = 0;
  double max_error = 0;
  for (size_t i = 0; i < ids.size(); ++i) {
    if (margins[i] <= 1e-3) break;
    const auto actual = static_cast<int32_t>(argmax(logits));
    EXPECT_EQ(actual, ids[i]) << "step=" << i;
    const auto ref = tensor_span<float>(expected_logits.select(0, i).value());
    const auto error = max_abs_diff(logits, ref);
    EXPECT_LE(error, 5e-5);
    max_error = std::max(max_error, double(error));
    ++checked;
    if (i + 1 != ids.size()) logits = run.step({&actual, 1}, {&zero, 1}).value();
  }
  std::cout << "M2_METRIC tiny_greedy_steps=" << checked << " tiny_decode_max_abs=" << max_error << '\n';
}

}  // namespace
}  // namespace ignis::test
