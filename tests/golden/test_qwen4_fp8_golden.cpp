#include <cstdlib>

#include "support/test_env.h"

namespace ignis::test {
namespace {

TEST(Qwen4Fp8Golden, BitExactWithPyTorch26) {
  constexpr auto path = "qwen4/fp8.safetensors";
  const char* dir = std::getenv("IGNIS_GOLDEN_DIR");
  if (!dir || !*dir || !std::filesystem::is_regular_file(golden_dir() / path)) {
    if (std::getenv("IGNIS_REQUIRE_QWEN4")) FAIL() << "Missing golden " << path;
    GTEST_SKIP() << "Missing golden " << path;
  }
  const auto golden = load_golden(path);
  ASSERT_TRUE(golden.ok()) << golden.status();
  const auto samples = golden->view("f32_inputs");
  const auto encoded = golden->view("encoded");
  const auto decoded = golden->view("decoded");
  ASSERT_TRUE(samples.ok()) << samples.status();
  ASSERT_TRUE(encoded.ok()) << encoded.status();
  ASSERT_TRUE(decoded.ok()) << decoded.status();
  ASSERT_EQ(samples->numel(), 65536);
  ASSERT_EQ(encoded->numel(), 65536);
  ASSERT_EQ(decoded->numel(), 256);
  ASSERT_EQ(samples->dtype(), DType::kF32);
  ASSERT_EQ(encoded->dtype(), DType::kU8);
  ASSERT_EQ(decoded->dtype(), DType::kF32);
  for (int64_t i = 0; i < samples->numel(); ++i) {
    ASSERT_EQ(f32_to_f8e4m3_bits(samples->data_as<float>()[i]), encoded->data_as<uint8_t>()[i])
        << i;
  }
  for (int64_t i = 0; i < decoded->numel(); ++i) {
    const auto got = f8e4m3_bits_to_f32(static_cast<uint8_t>(i));
    ASSERT_EQ(std::bit_cast<uint32_t>(got), std::bit_cast<uint32_t>(decoded->data_as<float>()[i]))
        << i;
  }
}

}  // namespace
}  // namespace ignis::test
