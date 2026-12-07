#include <cmath>
#include <random>

#include "ignis/backend/cpu_ref_backend.h"
#include "ignis/core/buffer.h"
#include "support/reference_ops.h"
#include "support/test_env.h"

namespace ignis::test {
namespace {

TEST(CpuBasicOps, WeightDtypesEmbeddingNormAndStridedGemm) {
  CpuRefBackend backend;
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> values(-1, 1);
  constexpr int64_t rows = 3, width = 4, outputs = 5;
  std::array<float, rows * width> input{};
  std::array<float, outputs * width> weights{};
  std::array<float, outputs> biases{};
  std::array<float, width> norm{};
  for (auto& f : input) f = values(rng);
  for (auto& f : weights) f = values(rng);
  for (auto& f : biases) f = values(rng);
  for (auto& f : norm) f = values(rng);
  auto& alloc = CpuAllocator::global();
  auto tensor = view(input.data(), {rows, width});
  for (const auto dtype : {DType::kF32, DType::kBF16, DType::kF16}) {
    const auto pack = [&](std::span<const float> data) {
      auto bytes = Buffer::allocate(alloc, data.size() * dtype_size(dtype)).value();
      EXPECT_TRUE(convert_from_f32(data.data(), dtype, bytes.data(), data.size()).ok());
      return bytes;
    };
    const auto w = pack(weights);
    const auto b = pack(biases);
    const auto nw = pack(norm);
    std::array<float, weights.size()> rounded_weights{};
    std::array<float, biases.size()> rounded_bias{};
    std::array<float, norm.size()> rounded_norm{};
    ASSERT_TRUE(convert_to_f32(w.data(), dtype, rounded_weights.data(), weights.size()).ok());
    ASSERT_TRUE(convert_to_f32(b.data(), dtype, rounded_bias.data(), biases.size()).ok());
    ASSERT_TRUE(convert_to_f32(nw.data(), dtype, rounded_norm.data(), norm.size()).ok());
    auto table = w.view(dtype, {outputs, width}).value();
    const auto bias = b.view(dtype, {outputs}).value();
    const auto norm_w = nw.view(dtype, {width}).value();
    std::array<float, rows * 8> big{};
    big.fill(-10);
    auto strided = view(big.data(), {rows, 8}).slice(1, 1, 6).value();
    const auto expected = reference_linear(input, rounded_weights, rounded_bias, width);
    const auto gemm = backend.gemm(tensor, table, bias, strided);
    ASSERT_TRUE(gemm.ok()) << gemm;
    for (int64_t m = 0; m < rows; ++m) {
      EXPECT_EQ(big[m * 8], -10);
      EXPECT_EQ(big[m * 8 + 6], -10);
      for (int64_t n = 0; n < outputs; ++n) EXPECT_EQ(big[m * 8 + n + 1], expected[m * outputs + n]);
    }

    std::array<int32_t, rows> ids{4, 2, 0};
    std::array<float, rows * width> out{};
    auto id_view = view(ids.data(), {rows});
    auto out_view = view(out.data(), {rows, width});
    ASSERT_TRUE(backend.embedding(id_view, table, out_view).ok());
    for (int64_t t = 0; t < rows; ++t) {
      for (int64_t i = 0; i < width; ++i) EXPECT_EQ(out[t * width + i], rounded_weights[ids[t] * width + i]);
    }
    ids[1] = -1;
    EXPECT_EQ(backend.embedding(id_view, table, out_view).code(), StatusCode::kOutOfRange);
    ids[1] = outputs;
    EXPECT_EQ(backend.embedding(id_view, table, out_view).code(), StatusCode::kOutOfRange);

    constexpr float eps = 1e-5f;
    const auto expected_norm = reference_norm(input, rounded_norm, eps);
    ASSERT_TRUE(backend.rmsnorm_residual(tensor, {}, norm_w, eps, out_view).ok());
    EXPECT_EQ(max_abs_diff(out, expected_norm), 0);
    std::array<float, rows * width> residual{}, summed{};
    std::array<float, rows * width> inplace = input;
    for (size_t i = 0; i < residual.size(); ++i) {
      residual[i] = values(rng);
      summed[i] = residual[i] + input[i];
    }
    auto residual_view = view(residual.data(), {rows, width});
    auto inplace_view = view(inplace.data(), {rows, width});
    ASSERT_TRUE(backend.rmsnorm_residual(inplace_view, residual_view, norm_w, eps, inplace_view).ok());
    EXPECT_EQ(residual, summed);
    EXPECT_EQ(max_abs_diff(inplace, reference_norm(summed, rounded_norm, eps)), 0);
    EXPECT_EQ(backend.rmsnorm_residual(tensor, tensor, norm_w, eps, out_view).code(),
              StatusCode::kInvalidArgument);
    EXPECT_EQ(backend.rmsnorm_residual(tensor, residual_view, norm_w, eps, residual_view).code(),
              StatusCode::kInvalidArgument);
  }
}

TEST(CpuBasicOps, SiluAndOverlappingRanges) {
  CpuRefBackend backend;
  std::array<float, 13> data{2, -1, 4, 3, -2, 8, -4, 2, 0.5f, -3, 4, 1};
  std::array<float, 6> actual{};
  const auto x = view(data.data(), {2, 6});
  ASSERT_TRUE(backend.silu_mul(x, view(actual.data(), {2, 3})).ok());
  for (int t = 0; t < 2; ++t) {
    for (int i = 0; i < 3; ++i) {
      const double g = data[t * 6 + i];
      EXPECT_EQ(actual[t * 3 + i], static_cast<float>(g * data[t * 6 + i + 3] / (1 + std::exp(-g))));
    }
  }
  EXPECT_EQ(backend.silu_mul(x, view(data.data() + 1, {2, 3})).code(), StatusCode::kInvalidArgument);
  auto alias = view(data.data(), {2, 2});
  const auto w = view(data.data() + 4, {2, 2});
  EXPECT_EQ(backend.gemm(alias, w, {}, view(data.data() + 1, {2, 2})).code(),
            StatusCode::kInvalidArgument);
}
}  // namespace
}  // namespace ignis::test
