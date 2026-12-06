#include <cmath>

#include "support/test_env.h"

namespace ignis::test {
namespace {

TEST(DTypeGolden, PyTorchConversions) {
  constexpr auto fixture = "dtype/dtype_golden.safetensors";
  IGNIS_GOLDEN_OR_SKIP("manifest.json");
  IGNIS_GOLDEN_OR_SKIP(fixture);
  auto golden = load_golden(fixture);
  ASSERT_TRUE(golden.ok()) << golden.status();
  const auto input = golden->view("f32_inputs").value();
  const auto bf = golden->view("to_bf16").value();
  const auto half = golden->view("to_f16").value();
  ASSERT_EQ(input.shape(), bf.shape());
  ASSERT_EQ(input.shape(), half.shape());
  const auto* floats = input.data_as<float>();
  const auto* bf_bits = bf.data_as<bf16_t>();
  const auto* half_bits = half.data_as<f16_t>();
  for (int64_t i = 0; i < input.numel(); ++i) {
    const auto b = f32_to_bf16_bits(floats[i]);
    const auto h = f32_to_f16_bits(floats[i]);
    if (std::isnan(floats[i])) {
      ASSERT_TRUE(std::isnan(bf16_bits_to_f32(b)) && std::isnan(f16_bits_to_f32(h)));
    } else {
      ASSERT_EQ(b, bf_bits[i].bits) << i;
      ASSERT_EQ(h, half_bits[i].bits) << i;
    }
  }
  const auto bf_f32 = golden->view("bf16_all_as_f32").value();
  const auto f16_f32 = golden->view("f16_all_as_f32").value();
  ASSERT_EQ(bf_f32.numel(), 65536);
  ASSERT_EQ(f16_f32.numel(), 65536);
  for (uint32_t i = 0; i < 65536; ++i) {
    const auto bits = static_cast<uint16_t>(i);
    const float got[] = {bf16_bits_to_f32(bits), f16_bits_to_f32(bits)};
    const float want[] = {bf_f32.data_as<float>()[i], f16_f32.data_as<float>()[i]};
    for (size_t j = 0; j < 2; ++j) {
      if (std::isnan(want[j])) ASSERT_TRUE(std::isnan(got[j])) << i;
      else ASSERT_EQ(std::bit_cast<uint32_t>(got[j]), std::bit_cast<uint32_t>(want[j])) << i;
    }
  }
}

}  // namespace
}  // namespace ignis::test
