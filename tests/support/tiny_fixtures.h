#pragma once

#include <filesystem>

#include "ignis/models/llama_family.h"
#include "ignis/models/qwen4_model.h"
#include "ignis/models/synthetic.h"
#include "support/test_env.h"

namespace ignis::test {

Status write_test_safetensors(const std::filesystem::path& path, std::string_view header,
                              std::span<const std::byte> data, uint64_t header_length = 0);

Status overwrite_fixture_tensor(const std::filesystem::path& dir, std::string_view suffix,
                                std::span<const std::byte> bytes);

struct SingleBatch {
  SingleBatch(std::span<const int32_t> ids, int32_t context, std::span<const int32_t> blocks,
              int32_t block_size, std::span<const int32_t> indices);
  ForwardBatch view(SequenceStateStore* state = nullptr, const int32_t* state_slot = nullptr);
  std::span<const int32_t> ids, blocks, indices;
  std::array<int32_t, 2> starts{};
  int32_t length = 0;
  std::vector<int32_t> positions, slots;
};

Result<std::vector<int32_t>> allocate_pages(PagedKvCache& kv, bool shuffled = false);
Result<std::vector<float>> forward_chunks(LlamaFamilyModel& model, std::span<const int32_t> ids,
                                          std::span<const int32_t> chunks, int32_t block_size = 16,
                                          bool shuffled = false);

struct Qwen4Run {
  static Result<Qwen4Run> create(Qwen4Model& model, int32_t pages, int32_t slots = 1, int32_t block_size = 16);
  Result<std::vector<float>> step(std::span<const int32_t> ids, std::span<const int32_t> indices,
                                   const Qwen4Trace& trace = {});
  Qwen4Model* model = nullptr;
  PagedKvCache cache;
  Arena arena;
  std::unique_ptr<SequenceStateStore> state;
  std::vector<int32_t> pages;
  int32_t slot = 0;
};

std::vector<int32_t> qwen4_prompt(int32_t length);
std::vector<std::byte> qwen4_state_bytes(const Qwen4TextConfig&, const Qwen4StateStore&, int32_t slot = -1);
std::vector<std::byte> qwen4_cache_bytes(const PagedKvCache&);

}  // namespace ignis::test
