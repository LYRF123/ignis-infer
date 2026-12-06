#include "ignis/backend/cpu_ref_backend.h"
#include "ignis/models/rope.h"
#include "support/tiny_fixtures.h"

namespace ignis::test {
namespace {

TEST(TinyGolden, ForwardAndDecodeAcrossThreeArchitecturesAndTwoDtypes) {
  CpuRefBackend backend;
  for (const auto name : {"llama", "llama-bf16", "qwen2", "qwen2-bf16", "qwen3", "qwen3-bf16"}) {
    SCOPED_TRACE(name);
    const auto dir = std::filesystem::path("tiny") / name;
    IGNIS_GOLDEN_OR_SKIP(dir / "golden.safetensors");
    auto golden = load_golden(dir / "golden.safetensors");
    ASSERT_TRUE(golden.ok()) << golden.status();
    auto model = LlamaFamilyModel::load_from_dir(golden_dir() / dir, backend, {40, 1, 64});
    ASSERT_TRUE(model.ok()) << model.status();
    const auto want_inv = golden->view("inv_freq").value();
    const auto inv = compute_inv_freq((*model)->config());
    ASSERT_EQ(inv.size(), static_cast<size_t>(want_inv.numel()));
    for (size_t i = 0; i < inv.size(); ++i) {
      const auto got = std::bit_cast<uint32_t>(inv[i]);
      const auto want = std::bit_cast<uint32_t>(want_inv.data_as<float>()[i]);
      EXPECT_LE(got >= want ? got - want : want - got, 1u) << i;
    }
    const auto ids = golden->view("input_ids").value();
    const auto logits = golden->view("logits").value();
    ASSERT_EQ(ids.numel(), 40);
    ASSERT_EQ(logits.shape(), (Shape{40, 512}));
    const std::span<const int32_t> tokens(ids.data_as<int32_t>(), 40);
    const std::span<const float> expected(logits.data_as<float>(), 40 * 512);
    const int32_t full[] = {40};
    std::vector<int32_t> steps(28, 1);
    steps[0] = 13;
    for (const auto chunks : {std::span<const int32_t>(full), std::span<const int32_t>(steps)}) {
      SCOPED_TRACE(chunks.size());
      auto actual = forward_chunks(**model, tokens, chunks);
      ASSERT_TRUE(actual.ok()) << actual.status();
      for (size_t pos = 0; pos < 40; ++pos) {
        const auto got = std::span(*actual).subspan(pos * 512, 512);
        const auto want = expected.subspan(pos * 512, 512);
        EXPECT_LE(max_abs_diff(got, want), 1e-4f) << pos;
        EXPECT_EQ(argmax(got), argmax(want)) << pos;
      }
    }
  }
}

}  // namespace
}  // namespace ignis::test
