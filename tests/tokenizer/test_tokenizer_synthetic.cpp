#include <fstream>

#include <nlohmann/json.hpp>

#include "ignis/models/synthetic.h"
#include "ignis/models/tokenizer.h"
#include "models/tokenizer/byte_level.h"
#include "support/test_env.h"

namespace ignis::test {
namespace {
using nlohmann::json;

json added(int id, std::string_view text, bool special = false) {
  return {{"id", id}, {"content", text}, {"normalized", false}, {"lstrip", false}, {"rstrip", false},
          {"single_word", false}, {"special", special}};
}
json fixture(const std::filesystem::path& dir) {
  EXPECT_TRUE(write_tiny_model(dir, {}).ok());
  std::ifstream file(dir / "tokenizer.json");
  return json::parse(file);
}

TEST(Tokenizer, BpeRanksLeftmostTieAndIgnoreMerges) {
  ScopedTempDir dir;
  auto j = fixture(dir.path());
  auto& model = j["model"];
  const int32_t aa = model["vocab"]["aa"].get<int32_t>();
  const int32_t ab = model["vocab"]["ab"].get<int32_t>();
  model["vocab"]["aaa"] = 330;
  model["vocab"]["aab"] = 331;
  model["merges"] = {"a a", "a b"};
  auto tok = Tokenizer::from_json_string(j.dump());
  ASSERT_TRUE(tok.ok()) << tok.status();
  EXPECT_EQ(tok->encode("aaa", false).value(), (std::vector<int32_t>{aa, 'a'}));
  EXPECT_EQ(tok->encode("aab", false).value(), (std::vector<int32_t>{aa, 'b'}));

  j["model"]["merges"] = json::array({json::array({"a", "b"}), json::array({"a", "a"})});
  tok = Tokenizer::from_json_string(j.dump());
  ASSERT_TRUE(tok.ok()) << tok.status();
  EXPECT_EQ(tok->encode("aab", false).value(), (std::vector<int32_t>{'a', ab}));
  j["model"]["ignore_merges"] = true;
  tok = Tokenizer::from_json_string(j.dump());
  ASSERT_TRUE(tok.ok()) << tok.status();
  EXPECT_EQ(tok->encode("aaa", false).value(), (std::vector<int32_t>{330}));
  EXPECT_EQ(tok->encode("aab", false).value(), (std::vector<int32_t>{331}));
}

TEST(Tokenizer, AddedBeforeNfcWithLongestMatchAndPostProcessor) {
  ScopedTempDir dir;
  auto j = fixture(dir.path());
  j["normalizer"] = {{"type", "NFC"}};
  j["added_tokens"].push_back(added(330, "<a"));
  j["added_tokens"].push_back(added(331, "<a>"));
  j["added_tokens"].push_back(added(332, "<ab>"));
  j["added_tokens"].push_back(added('e', "e"));
  j["added_tokens"].push_back(added(334, "<bos>", true));
  j["post_processor"] = {{"type", "TemplateProcessing"},
      {"single", {{{"SpecialToken", {{"id", "<bos>"}, {"type_id", 0}}}},
                  {{"Sequence", {{"id", "A"}, {"type_id", 0}}}}}},
      {"special_tokens", {{"<bos>", {{"id", "<bos>"}, {"ids", {334}}, {"tokens", {"<bos>"}}}}}}};
  auto tok = Tokenizer::from_json_string(j.dump());
  ASSERT_TRUE(tok.ok()) << tok.status();
  EXPECT_EQ(tok->encode("<a><ab><a", false).value(), (std::vector<int32_t>{331, 332, 330}));
  EXPECT_EQ(tok->encode("<a>", true).value(), (std::vector<int32_t>{334, 331}));
  EXPECT_EQ(tok->encode("e\u0301", false).value(), (std::vector<int32_t>{'e', 0xcc, 0x81}));
  EXPECT_EQ(tok->encode("a\u030a", false).value(), tok->encode("å", false).value());
  EXPECT_EQ(tok->decode(std::array<int32_t, 2>{334, 331}, true).value(), "<a>");
  EXPECT_TRUE(tok->is_special(334));
  EXPECT_EQ(tok->token_to_id("<ab>"), 332);

  const json bos = j["post_processor"];
  auto after = bos;
  after["single"][0]["SpecialToken"]["id"] = "<a";
  after["special_tokens"] = {{"<a", {{"id", "<a"}, {"ids", {330}}, {"tokens", {"<a"}}}}};
  const json nested = {{"type", "Sequence"}, {"processors", json::array({after})}};
  j["post_processor"] = {{"type", "Sequence"}, {"processors", json::array({bos, nested})}};
  tok = Tokenizer::from_json_string(j.dump());
  ASSERT_TRUE(tok.ok()) << tok.status();
  EXPECT_EQ(tok->encode("<a>", true).value(), (std::vector<int32_t>{330, 334, 331}));
}

TEST(Tokenizer, ByteMappingLossyAndStreaming) {
  ScopedTempDir dir;
  const auto j = fixture(dir.path());
  auto tok = Tokenizer::from_json_string(j.dump());
  ASSERT_TRUE(tok.ok()) << tok.status();
  std::string bytes;
  for (int id = 0; id < 256; ++id) bytes += static_cast<char>(id);
  const auto encoded = detail::byte_encode(bytes);
  std::string decoded;
  detail::append_decoded_bytes(encoded, decoded);
  EXPECT_EQ(decoded, bytes);
  EXPECT_EQ(tok->decode(std::array<int32_t, 3>{0xf0, 0x9f, 0x98}, false).value(), "�");
  EXPECT_EQ(tok->decode(std::array<int32_t, 2>{0xe0, 0x80}, false).value(), "��");
  EXPECT_EQ(tok->decode(std::array<int32_t, 1>{3000}, false).status().code(), StatusCode::kOutOfRange);
  StreamDecoder decoder(*tok, true);
  EXPECT_EQ(decoder.push(0xc3).value(), "");
  EXPECT_EQ(decoder.push(319).value(), "");
  EXPECT_EQ(decoder.push(0xa9).value(), "é");
  EXPECT_EQ(decoder.flush(), "");
  EXPECT_EQ(decoder.push(0xf0).value(), "");
  EXPECT_EQ(decoder.flush(), "�");
  for (const std::string_view invalid : {"\xc0\xaf", "\xed\xa0\x80", "\xf4\x90\x80\x80", "\xf0\x9f"}) {
    EXPECT_EQ(tok->encode(invalid, false).status().code(), StatusCode::kInvalidArgument);
  }
  auto unsupported = j;
  unsupported["model"]["mystery"] = true;
  const auto status = Tokenizer::from_json_string(unsupported.dump()).status();
  EXPECT_EQ(status.code(), StatusCode::kUnimplemented);
  EXPECT_NE(status.message().find("model.mystery"), std::string::npos);
}

TEST(Tokenizer, ByteLevelFallsBackForEntireMixedToken) {
  ScopedTempDir dir;
  auto j = fixture(dir.path());
  j["model"]["vocab"]["Ġ猫Ċ"] = 320;
  auto tok = Tokenizer::from_json_string(j.dump());
  ASSERT_TRUE(tok.ok()) << tok.status();
  const std::array<int32_t, 3> ids{'a', 320, 'b'};
  EXPECT_EQ(tok->decode(ids, false).value(), "aĠ猫Ċb");
  StreamDecoder decoder(*tok, false);
  EXPECT_EQ(decoder.push(ids[0]).value(), "a");
  EXPECT_EQ(decoder.push(ids[1]).value(), "Ġ猫Ċ");
  EXPECT_EQ(decoder.push(ids[2]).value(), "b");
  EXPECT_EQ(decoder.flush(), "");
}

TEST(Tokenizer, BoundedNestedPostProcessors) {
  ScopedTempDir dir;
  auto j = fixture(dir.path());
  const json leaf = {{"type", "ByteLevel"}};
  json nested = leaf;
  for (int depth = 0; depth < 32; ++depth) {
    nested = {{"type", "Sequence"}, {"processors", json::array({std::move(nested)})}};
  }
  j["post_processor"] = nested;
  auto tok = Tokenizer::from_json_string(j.dump());
  ASSERT_TRUE(tok.ok()) << tok.status();
  EXPECT_EQ(tok->encode("a", true).value(), (std::vector<int32_t>{'a'}));

  for (int depth = 0; depth < 48; ++depth) {
    nested = {{"type", "Sequence"}, {"processors", json::array({std::move(nested)})}};
  }
  j["post_processor"] = std::move(nested);
  EXPECT_EQ(Tokenizer::from_json_string(j.dump()).status().code(), StatusCode::kDataLoss);

  j.erase("post_processor");
  std::string adversarial = j.dump();
  adversarial.pop_back();
  adversarial += R"(,"post_processor":)";
  for (int depth = 0; depth < 4096; ++depth) {
    adversarial += R"({"type":"Sequence","processors":[)";
  }
  adversarial += leaf.dump();
  for (int depth = 0; depth < 4096; ++depth) adversarial += "]}";
  adversarial += '}';
  EXPECT_EQ(Tokenizer::from_json_string(adversarial).status().code(), StatusCode::kDataLoss);

  j["post_processor"] = {{"type", "Sequence"}, {"processors", std::vector<json>(4096, leaf)}};
  EXPECT_EQ(Tokenizer::from_json_string(j.dump()).status().code(), StatusCode::kDataLoss);
}

}  // namespace
}  // namespace ignis::test
