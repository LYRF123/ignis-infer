#include <fstream>

#include "support/tiny_fixtures.h"

namespace ignis::test {
namespace {

TEST(Safetensors, WriterReaderRoundTripAllDtypes) {
  ScopedTempDir dir;
  SafetensorsWriter writer;
  constexpr std::array<std::byte, 16> bytes{};
  for (const auto dtype : {DType::kF32, DType::kF16, DType::kBF16, DType::kF64, DType::kI8,
                           DType::kU8, DType::kI16, DType::kI32, DType::kI64, DType::kBool, DType::kF8E4M3}) {
    ASSERT_TRUE(writer.add(std::string(dtype_name(dtype)), dtype, {2},
                           std::span(bytes).first(2 * dtype_size(dtype))).ok());
  }
  ASSERT_TRUE(writer.add("scalar", DType::kF32, {}, std::span(bytes).first(4)).ok());
  ASSERT_TRUE(writer.add("empty", DType::kI64, {0, 2}, {}).ok());
  EXPECT_EQ(writer.add("scalar", DType::kF32, {}, std::span(bytes).first(4)).code(),
            StatusCode::kInvalidArgument);
  writer.set_metadata("format", "pt");
  auto file = dir.path() / "model.safetensors";
  ASSERT_TRUE(writer.write(file).ok());
  auto result = SafetensorsFile::open(file);
  ASSERT_TRUE(result.ok()) << result.status();
  auto& opened = *result;
  EXPECT_EQ(opened.metadata().at("format"), "pt");
  EXPECT_EQ(reinterpret_cast<uintptr_t>(opened.data_base()) % 8, 0u);
  EXPECT_EQ(opened.tensors().size(), 13u);
  for (const auto& tensor : opened.tensors()) {
    const auto v = opened.view(tensor.name);
    ASSERT_TRUE(v.ok()) << v.status();
    EXPECT_EQ(v->shape(), tensor.shape);
    EXPECT_EQ(v->data(), opened.data_base() + tensor.begin);
    EXPECT_EQ(v->dtype(), tensor.dtype);
  }
  EXPECT_EQ(opened.view("scalar")->rank(), 0);
  EXPECT_EQ(opened.view("empty")->numel(), 0);
}

TEST(Safetensors, RejectsMalformedHeaderAndDataLayout) {
  ScopedTempDir dir;
  auto path = dir.path() / "broken.safetensors";
  std::ofstream(path) << "tiny";
  EXPECT_EQ(SafetensorsFile::open(path).status().code(), StatusCode::kDataLoss);
  constexpr std::array<std::byte, 8> bytes{};
  for (const uint64_t length : {100'000'001ULL, 10'000ULL}) {
    ASSERT_TRUE(write_test_safetensors(path, "{}", {}, length).ok());
    EXPECT_EQ(SafetensorsFile::open(path).status().code(), StatusCode::kDataLoss);
  }
  for (const char* header : {
       "{", R"({"a":{"dtype":"F32","shape":[-2],"data_offsets":[0,8]}})",
       R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,12]}})",
       R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})",
       R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})",
       R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,8]}})",
       R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})",
       R"({"__metadata__":{"format":4}})"}) {
    ASSERT_TRUE(write_test_safetensors(path, header, bytes).ok());
    EXPECT_EQ(SafetensorsFile::open(path).status().code(), StatusCode::kDataLoss) << header;
  }
  ASSERT_TRUE(write_test_safetensors(path,
      R"({"a":{"dtype":"UNKNOWN","shape":[8],"data_offsets":[0,8]}})", bytes).ok());
  EXPECT_EQ(SafetensorsFile::open(path).status().code(), StatusCode::kInvalidArgument);
  ASSERT_TRUE(write_test_safetensors(path,
      R"({"a":{"dtype":"F8_E5M2","shape":[8],"data_offsets":[0,8]}})", bytes).ok());
  EXPECT_EQ(SafetensorsFile::open(path).status().code(), StatusCode::kUnimplemented);
}

TEST(Safetensors, RejectsInvalidBoolPayloadWithTensorName) {
  ScopedTempDir dir;
  const auto path = dir.path() / "bool.safetensors";
  constexpr auto header = R"({"mask":{"dtype":"BOOL","shape":[2],"data_offsets":[0,2]}})";
  std::array bytes{std::byte{0}, std::byte{1}};
  ASSERT_TRUE(write_test_safetensors(path, header, bytes).ok());
  auto valid = SafetensorsFile::open(path);
  ASSERT_TRUE(valid.ok()) << valid.status();
  auto mask = valid->view("mask").value();
  EXPECT_FALSE(mask.data_as<bool>()[0]);
  EXPECT_TRUE(mask.data_as<bool>()[1]);

  for (const auto invalid : {std::byte{2}, std::byte{0xff}}) {
    bytes[1] = invalid;
    ASSERT_TRUE(write_test_safetensors(path, header, bytes).ok());
    auto result = SafetensorsFile::open(path);
    ASSERT_EQ(result.status().code(), StatusCode::kDataLoss);
    EXPECT_NE(result.status().message().find("mask"), std::string::npos);
  }
}

}  // namespace
}  // namespace ignis::test
