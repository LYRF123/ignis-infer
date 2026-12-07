#include "support/tiny_fixtures.h"

#include <algorithm>
#include <fstream>
#include <numeric>
#include <random>

namespace ignis::test {

Status write_test_safetensors(const std::filesystem::path& path, std::string_view header,
                              std::span<const std::byte> bytes, uint64_t header_length) {
  std::ofstream file(path, std::ios::binary);
  if (!header_length) header_length = header.size();
  file.write(reinterpret_cast<const char*>(&header_length), sizeof(header_length));
  file.write(header.data(), static_cast<std::streamsize>(header.size()));
  if (!bytes.empty()) {
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  }
  file.close();
  return file ? Status() : io_error("write test safetensors");
}

SingleBatch::SingleBatch(std::span<const int32_t> input, int32_t context,
                         std::span<const int32_t> block_ids, int32_t block_size,
                         std::span<const int32_t> gather)
    : ids(input), blocks(block_ids), indices(gather),
      starts{0, static_cast<int32_t>(input.size())}, length(context + starts[1]),
      positions(input.size()), slots(input.size()) {
  for (size_t i = 0; i < input.size(); ++i) {
    const auto pos = context + static_cast<int32_t>(i);
    positions[i] = pos;
    slots[i] = blocks[pos / block_size] * block_size + pos % block_size;
  }
}

ForwardBatch SingleBatch::view() {
  const auto count = starts[1];
  return {test::view(ids.data(), {count}),
          {1, count, count, length, test::view(starts.data(), {2}), test::view(&length, {1}),
           test::view(blocks.data(), {1, static_cast<int64_t>(blocks.size())}),
           test::view(slots.data(), {count}), test::view(positions.data(), {count})},
          test::view(indices.data(), {static_cast<int64_t>(indices.size())})};
}
Result<std::vector<int32_t>> allocate_pages(PagedKvCache& kv, bool shuffled) {
  std::vector<int32_t> all;
  for (int32_t i = 0; i < kv.config().num_blocks; ++i) {
    IGNIS_ASSIGN_OR_RETURN(auto block, kv.allocate_block());
    all.push_back(block);
  }
  if (shuffled) {
    std::mt19937 rng(131);
    std::shuffle(all.begin(), all.end(), rng);
    if (std::is_sorted(all.rbegin(), all.rend())) std::reverse(all.begin(), all.end());
    for (const auto block : all) IGNIS_RETURN_IF_ERROR(kv.free_block(block));
    for (auto& block : all) {
      IGNIS_ASSIGN_OR_RETURN(block, kv.allocate_block());
    }
  }
  return all;
}

Result<std::vector<float>> forward_chunks(LlamaFamilyModel& model, std::span<const int32_t> ids,
                                          std::span<const int32_t> chunks, int32_t block_size,
                                          bool shuffled) {
  const auto vocab = model.config().vocab_size;
  const auto pages = static_cast<int32_t>((ids.size() + block_size - 1) / block_size);
  auto& alloc = CpuAllocator::global();
  IGNIS_ASSIGN_OR_RETURN(auto kv, PagedKvCache::create(alloc, model.kv_cache_config(pages, block_size)));
  IGNIS_ASSIGN_OR_RETURN(auto blocks, allocate_pages(kv, shuffled));
  IGNIS_ASSIGN_OR_RETURN(auto arena, Arena::create(alloc, model.arena_bytes()));
  std::vector<float> output(ids.size() * vocab);
  size_t context = 0;
  for (int32_t count : chunks) {
    if (count <= 0 || static_cast<size_t>(count) > ids.size() - context) {
      return invalid_argument("test chunk exceeds sequence");
    }
    std::vector<int32_t> indices(count);
    std::iota(indices.begin(), indices.end(), 0);
    SingleBatch batch(ids.subspan(context, count), static_cast<int32_t>(context), blocks, block_size, indices);
    auto logits = view(output.data() + context * vocab, {count, vocab});
    IGNIS_RETURN_IF_ERROR(model.forward(batch.view(), kv, arena, logits));
    EXPECT_EQ(arena.used(), 0u);
    EXPECT_LE(arena.high_water(), model.arena_bytes());
    context += count;
  }
  if (context != ids.size()) return invalid_argument("test chunks did not cover sequence");
  return output;
}

}  // namespace ignis::test
