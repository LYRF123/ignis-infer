#pragma once

#include <filesystem>

#include "ignis/models/llama_family.h"
#include "ignis/models/synthetic.h"
#include "support/test_env.h"

namespace ignis::test {

Status write_test_safetensors(const std::filesystem::path& path, std::string_view header,
                              std::span<const std::byte> data, uint64_t header_length = 0);

struct SingleBatch {
  SingleBatch(std::span<const int32_t> ids, int32_t context, std::span<const int32_t> blocks,
              int32_t block_size, std::span<const int32_t> indices);
  ForwardBatch view();
  std::span<const int32_t> ids, blocks, indices;
  std::array<int32_t, 2> starts{};
  int32_t length = 0;
  std::vector<int32_t> positions, slots;
};

Result<std::vector<int32_t>> allocate_pages(PagedKvCache& kv, bool shuffled = false);
Result<std::vector<float>> forward_chunks(LlamaFamilyModel& model, std::span<const int32_t> ids,
                                          std::span<const int32_t> chunks, int32_t block_size = 16,
                                          bool shuffled = false);

}  // namespace ignis::test
