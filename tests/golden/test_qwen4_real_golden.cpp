#include <array>
#include <cstring>
#include <iostream>

#include "golden/qwen4_golden_utils.h"
#include "ignis/backend/cpu_ref_backend.h"

namespace ignis::test {
namespace {

class Qwen4RealGolden : public testing::Test {
 protected:
  void SetUp() override {
    const auto model_dir = std::getenv("IGNIS_QWEN4_DIR");
    const auto golden_dir = std::getenv("IGNIS_QWEN4_M2_GOLDEN_DIR");
    const auto path = golden_dir ? std::filesystem::path(golden_dir) / "real_hf_golden.safetensors"
                                 : std::filesystem::path{};
    if (!model_dir || !std::filesystem::is_regular_file(path)) {
      if (env_enabled("IGNIS_REQUIRE_QWEN4_M2")) FAIL() << "Real Qwen4 checkpoint or M2 golden missing";
      GTEST_SKIP() << "Set IGNIS_QWEN4_DIR and IGNIS_QWEN4_M2_GOLDEN_DIR for H100 acceptance";
    }
    const auto thread_text = std::getenv("IGNIS_M2_THREADS");
    const auto threads = thread_text ? std::atoi(thread_text) : 12;
    ASSERT_GT(threads, 0);
    auto file = SafetensorsFile::open(path);
    ASSERT_TRUE(file.ok()) << file.status();
    golden.emplace(std::move(*file));
    backend = make_cpu_ref_backend({threads});
    auto loaded = Qwen4Model::load_from_dir(model_dir, *backend, {512, 1, 2304});
    ASSERT_TRUE(loaded.ok()) << loaded.status();
    model = std::move(*loaded);
  }

  std::string prefix(int prompt) const { return str_cat("p", prompt, "_"); }
  TensorView get(int p, std::string_view key) const { return named(*golden, prefix(p), key); }

  Qwen4Run open_run(size_t length) {
    return Qwen4Run::create(*model, static_cast<int32_t>((length + 15) / 16)).value();
  }

  void print(std::string_view key, const LogitMetrics& metrics) {
    std::cout << "M2_METRIC " << key << "_max_abs=" << metrics.max_abs << ' ' << key
              << "_min_cosine=" << metrics.min_cosine << ' ' << key << "_top1_checks=" << metrics.top1_checks
              << ' ' << key << "_top5_checks=" << metrics.top5_checks << '\n';
  }

  std::optional<SafetensorsFile> golden;
  std::unique_ptr<Backend> backend;
  std::unique_ptr<Qwen4Model> model;
};

TEST_F(Qwen4RealGolden, PrefillLogitsP1toP6) {
  LogitMetrics metrics;
  int64_t router_exceptions = 0, router_compared = 0;
  for (int p = 1; p <= 6; ++p) {
    SCOPED_TRACE(p);
    const auto prompt = tensor_span<int32_t>(get(p, "ids"));
    auto run = open_run(prompt.size());
    TraceComparison trace{*golden, prefix(p), 0, 0, false, false, true, false};
    const auto logits = run.step(prompt, all_indices(prompt.size()), trace.trace());
    ASSERT_TRUE(logits.ok()) << logits.status();
    const auto ref = get(p, "logits"), ids = get(p, "top6_ids"), values = get(p, "top6_values");
    ASSERT_EQ(prompt.size(), static_cast<size_t>(ref.dim(0)));
    for (size_t i = 0; i < prompt.size(); ++i) {
      metrics.compare(std::span(*logits).subspan(i * ref.dim(1), ref.dim(1)),
          tensor_span<float>(ref.select(0, i).value()), tensor_span<int32_t>(ids.select(0, i).value()),
          tensor_span<double>(values.select(0, i).value()));
    }
    router_compared += trace.router_compared;
    router_exceptions += trace.router_exceptions;
  }
  EXPECT_LE(router_exceptions * 1000, router_compared);
  print("real_prefill", metrics);
  std::cout << "M2_METRIC real_prefill_router_exceptions=" << router_exceptions
            << " real_prefill_router_compared=" << router_compared << '\n';
}

TEST_F(Qwen4RealGolden, LayerwiseP1) {
  const auto prompt = tensor_span<int32_t>(get(1, "ids"));
  auto run = open_run(prompt.size());
  TraceComparison trace{*golden, "p1_", 0, 0, false, true, false, false};
  const auto last = static_cast<int32_t>(prompt.size() - 1);
  const auto result = run.step(prompt, {&last, 1}, trace.trace());
  ASSERT_TRUE(result.ok()) << result.status();
  std::cout << "M2_METRIC real_layerwise_max_l2=" << trace.max_relative_l2
            << " real_first_diverging_layer=" << (trace.first_layer == INT32_MAX ? -2 : trace.first_layer) << '\n';
}

TEST_F(Qwen4RealGolden, SparseLongP7) {
  const auto prompt = tensor_span<int32_t>(get(7, "ids"));
  ASSERT_EQ(prompt.size(), 2304u);
  auto run = open_run(prompt.size());
  const auto indices = tensor_span<int32_t>(get(7, "positions"));
  const auto ref = get(7, "logits"), ids = get(7, "top20_ids"), values = get(7, "top20_values");
  const auto vocab = ref.dim(1);
  const auto limit = model->limits().max_num_tokens;
  TraceComparison trace{*golden, "p7_", 0, 2051, false, false, true, true};
  LogitMetrics metrics;
  for (size_t offset = 0; offset < prompt.size();) {
    const auto count = std::min(prompt.size() - offset, static_cast<size_t>(limit));
    std::vector<int32_t> local;
    std::vector<size_t> row;
    for (size_t i = 0; i < indices.size(); ++i) {
      if (static_cast<size_t>(indices[i]) >= offset && static_cast<size_t>(indices[i]) < offset + count) {
        local.push_back(static_cast<int32_t>(indices[i] - offset));
        row.push_back(i);
      }
    }
    if (local.empty()) local.push_back(static_cast<int32_t>(count - 1));
    trace.offset = offset;
    const auto logits = run.step(prompt.subspan(offset, count), local, trace.trace());
    ASSERT_TRUE(logits.ok()) << logits.status();
    for (size_t i = 0; i < row.size(); ++i) {
      metrics.compare(std::span(*logits).subspan(i * vocab, vocab), tensor_span<float>(ref.select(0, row[i]).value()),
          tensor_span<int32_t>(ids.select(0, indices[row[i]]).value()),
          tensor_span<double>(values.select(0, indices[row[i]]).value()));
    }
    offset += count;
  }
  EXPECT_LE(trace.router_exceptions * 1000, trace.router_compared);
  print("real_sparse", metrics);
  std::cout << "M2_METRIC real_sparse_router_exceptions=" << trace.router_exceptions
            << " real_sparse_router_compared=" << trace.router_compared
            << " real_sparse_mask_exceptions=" << trace.mask_exceptions << '\n';
}

TEST_F(Qwen4RealGolden, TeacherForcedDecode) {
  LogitMetrics metrics;
  for (int p = 1; p <= 6; ++p) {
    SCOPED_TRACE(p);
    const auto prompt = tensor_span<int32_t>(get(p, "ids"));
    const auto continuation = tensor_span<int32_t>(get(p, "decode_ids"));
    const auto ref = get(p, "decode_logits");
    auto run = open_run(prompt.size() + continuation.size());
    const int32_t last = static_cast<int32_t>(prompt.size() - 1), zero = 0;
    auto logits = run.step(prompt, {&last, 1}).value();
    for (size_t i = 0; i < continuation.size(); ++i) {
      const auto expected = tensor_span<float>(ref.select(0, i).value());
      ASSERT_GE(expected.size(), 6u);
      ASSERT_TRUE(std::all_of(expected.begin(), expected.end(), [](float value) { return std::isfinite(value); }))
          << "non-finite reference logit at decode step " << i;
      auto order = all_indices(expected.size());
      const auto better = [&](int32_t a, int32_t b) { return expected[a] == expected[b] ? a < b : expected[a] > expected[b]; };
      std::partial_sort(order.begin(), order.begin() + 6, order.end(), better);
      std::array<double, 6> values{};
      for (size_t j = 0; j < values.size(); ++j) values[j] = expected[order[j]];
      metrics.compare(logits, expected, std::span(order).first(6), values);
      if (i + 1 != continuation.size()) logits = run.step(continuation.subspan(i, 1), {&zero, 1}).value();
    }
  }
  print("real_teacher_forced", metrics);
}

TEST_F(Qwen4RealGolden, GreedyContinuation) {
  size_t checked = 0;
  for (int p = 1; p <= 6; ++p) {
    const auto prompt = tensor_span<int32_t>(get(p, "ids"));
    const auto expected = tensor_span<int32_t>(get(p, "decode_ids"));
    const auto margins = tensor_span<double>(get(p, "decode_margins"));
    auto run = open_run(prompt.size() + expected.size());
    const int32_t last = static_cast<int32_t>(prompt.size() - 1), zero = 0;
    auto logits = run.step(prompt, {&last, 1}).value();
    ASSERT_EQ(expected.size(), margins.size());
    for (size_t i = 0; i < expected.size() && margins[i] >= 0.05; ++i) {
      const auto token = static_cast<int32_t>(argmax(logits));
      ASSERT_EQ(token, expected[i]) << "prompt=" << p << " step=" << i;
      ++checked;
      if (i + 1 < expected.size() && margins[i + 1] >= 0.05) logits = run.step({&token, 1}, {&zero, 1}).value();
    }
  }
  std::cout << "M2_METRIC real_greedy_steps=" << checked << '\n';
}

TEST_F(Qwen4RealGolden, ChunkedEqualsPrefillP1) {
  const auto prompt = tensor_span<int32_t>(get(1, "ids"));
  auto full = open_run(prompt.size());
  auto chunked = open_run(prompt.size());
  const auto exact = full.step(prompt, all_indices(prompt.size())).value();
  const auto vocab = model->config().vocab_size;
  for (size_t pos = 0; pos < prompt.size();) {
    const auto count = std::min<size_t>(3, prompt.size() - pos);
    const auto part = chunked.step(prompt.subspan(pos, count), all_indices(count)).value();
    EXPECT_EQ(std::memcmp(exact.data() + pos * vocab, part.data(), part.size() * sizeof(float)), 0);
    pos += count;
  }
  const auto& cfg = model->qwen4_config().text;
  EXPECT_EQ(qwen4_state_bytes(cfg, static_cast<Qwen4StateStore&>(*full.state)),
            qwen4_state_bytes(cfg, static_cast<Qwen4StateStore&>(*chunked.state)));
}

}  // namespace
}  // namespace ignis::test
