#include <fstream>

#include "support/tiny_fixtures.h"

namespace ignis::test {
namespace {

TEST(WeightStore, CopiesMisalignedWeight) {
  ScopedTempDir dir;
  const auto path = dir.path() / "model.safetensors";
  std::string header = R"({"value":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
  header.append((4 - header.size() % 4) % 4 + 1, ' ');
  const float value = 3.5f;
  ASSERT_TRUE(write_test_safetensors(path, header, std::as_bytes(std::span(&value, 1))).ok());
  auto reader = SafetensorsFile::open(path);
  ASSERT_TRUE(reader.ok()) << reader.status();
  EXPECT_EQ(reader->view("value").status().code(), StatusCode::kFailedPrecondition);
  const auto store = WeightStore::open_dir(dir.path());
  ASSERT_TRUE(store.ok()) << store.status();
  EXPECT_EQ((*store)->num_aligned_copies(), 1u);
  EXPECT_EQ(*(*store)->get("value")->data_as<float>(), value);
}

TEST(WeightStore, IndexMappingAndErrors) {
  ScopedTempDir dir;
  const float value = 3.0f;
  for (const char* name : {"left", "right"}) {
    SafetensorsWriter writer;
    ASSERT_TRUE(writer.add(name, DType::kF32, {}, std::as_bytes(std::span(&value, 1))).ok());
    ASSERT_TRUE(writer.write(dir.path() / str_cat(name, ".safetensors")).ok());
  }
  const auto index = dir.path() / "model.safetensors.index.json";
  const auto check = [&](const char* input, StatusCode expected) {
    std::ofstream(index) << input;
    EXPECT_EQ(WeightStore::open_dir(dir.path()).status().code(), expected);
  };
  check(R"({"weight_map":{"left":"left.safetensors","right":"right.safetensors"}})", StatusCode::kOk);
  check(R"({"weight_map":{"left":"missing.safetensors"}})", StatusCode::kNotFound);
  check(R"({"weight_map":{"left":"right.safetensors"}})", StatusCode::kDataLoss);
  check(R"({"weight_map":{"left":"../x"}})", StatusCode::kInvalidArgument);

  SafetensorsWriter duplicate;
  ASSERT_TRUE(duplicate.add("left", DType::kF32, {}, std::as_bytes(std::span(&value, 1))).ok());
  ASSERT_TRUE(duplicate.write(dir.path() / "duplicate.safetensors").ok());
  check(R"({"weight_map":{"left":"left.safetensors","right":"duplicate.safetensors"}})", StatusCode::kDataLoss);

  // Duplicate JSON keys inside weight_map must fail even when the surviving mapping is valid.
  check(R"({"weight_map":{"left":"left.safetensors","left":"left.safetensors"}})", StatusCode::kDataLoss);
  check(R"({"weight_map":{"left":"right.safetensors","left":"left.safetensors"}})", StatusCode::kDataLoss);

  // Tensors present in an opened shard but omitted from weight_map must fail (including filtered).
  SafetensorsWriter extra;
  ASSERT_TRUE(extra.add("left", DType::kF32, {}, std::as_bytes(std::span(&value, 1))).ok());
  ASSERT_TRUE(extra.add("unlisted", DType::kF32, {}, std::as_bytes(std::span(&value, 1))).ok());
  ASSERT_TRUE(extra.write(dir.path() / "extra.safetensors").ok());
  check(R"({"weight_map":{"left":"extra.safetensors"}})", StatusCode::kDataLoss);

  SafetensorsWriter extra_filtered;
  ASSERT_TRUE(extra_filtered.add("left", DType::kF32, {}, std::as_bytes(std::span(&value, 1))).ok());
  ASSERT_TRUE(extra_filtered.add("model.visual.unlisted", DType::kF32, {},
                                 std::as_bytes(std::span(&value, 1))).ok());
  ASSERT_TRUE(extra_filtered.write(dir.path() / "extra_filtered.safetensors").ok());
  std::ofstream(index) << R"({"weight_map":{"left":"extra_filtered.safetensors"}})";
  const WeightFilter filter{{"model.visual.", "mtp."}};
  EXPECT_EQ(WeightStore::open_dir(dir.path(), filter).status().code(), StatusCode::kDataLoss);
}

TEST(WeightStore, IndexedShardSymlinksStayInModelOrVerifiedHubCache) {
  ScopedTempDir dir;
  const auto model = dir.path() / "model";
  std::filesystem::create_directory(model);
  const auto external = dir.path() / "external.safetensors";
  SafetensorsWriter writer;
  const float value = 3.f;
  ASSERT_TRUE(writer.add("value", DType::kF32, {}, std::as_bytes(std::span(&value, 1))).ok());
  ASSERT_TRUE(writer.write(external).ok());
  constexpr auto index = R"({"weight_map":{"value":"shard.safetensors"}})";
  std::ofstream(model / "model.safetensors.index.json") << index;
  std::filesystem::create_symlink(external, model / "shard.safetensors");
  EXPECT_EQ(WeightStore::open_dir(model).status().code(), StatusCode::kInvalidArgument);

  std::filesystem::remove(model / "shard.safetensors");
  std::filesystem::create_directory(model / "local");
  ASSERT_TRUE(writer.write(model / "local/data.safetensors").ok());
  std::filesystem::create_symlink("local/data.safetensors", model / "shard.safetensors");
  EXPECT_TRUE(WeightStore::open_dir(model).ok());

  const auto repo = dir.path() / "models--example--weights";
  const auto revision = repo / "snapshots" / std::string(40, 'a');
  const auto blobs = repo / "blobs";
  const std::string hash(64, 'b');
  std::filesystem::create_directories(revision);
  std::filesystem::create_directory(blobs);
  ASSERT_TRUE(writer.write(blobs / hash).ok());
  std::ofstream(revision / "model.safetensors.index.json") << index;
  std::filesystem::create_symlink(std::filesystem::path("../../blobs") / hash,
                                  revision / "shard.safetensors");
  EXPECT_TRUE(WeightStore::open_dir(revision).ok());
  std::filesystem::remove(blobs / hash);
  std::filesystem::create_symlink(external, blobs / hash);
  EXPECT_EQ(WeightStore::open_dir(revision).status().code(), StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace ignis::test
