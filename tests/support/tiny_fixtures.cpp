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

Status overwrite_fixture_tensor(const std::filesystem::path& dir, std::string_view suffix,
                                std::span<const std::byte> bytes) {
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (entry.path().extension() != ".safetensors") continue;
    IGNIS_ASSIGN_OR_RETURN(const auto mapped, SafetensorsFile::open(entry.path()));
    for (const auto& info : mapped.tensors()) {
      if (!info.name.ends_with(suffix)) continue;
      if (bytes.size() > info.end - info.begin) return invalid_argument("patch exceeds tensor");
      const auto data_offset = std::filesystem::file_size(entry.path()) - mapped.data_size();
      std::fstream file(entry.path(), std::ios::binary | std::ios::in | std::ios::out);
      file.seekp(static_cast<std::streamoff>(data_offset + info.begin));
      file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
      file.close();
      return file ? Status{} : io_error("could not patch fixture tensor");
    }
  }
  return not_found(std::string(suffix));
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

ForwardBatch SingleBatch::view(SequenceStateStore* state, const int32_t* state_slot) {
  const auto count = starts[1];
  return {test::view(ids.data(), {count}),
          {1, count, count, length, test::view(starts.data(), {2}), test::view(&length, {1}),
           test::view(blocks.data(), {1, static_cast<int64_t>(blocks.size())}),
           test::view(slots.data(), {count}), test::view(positions.data(), {count})},
          test::view(indices.data(), {static_cast<int64_t>(indices.size())}), state,
          state_slot ? test::view(state_slot, {1}) : TensorView{}};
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

Result<Qwen4Run> Qwen4Run::create(Qwen4Model& model, int32_t pages, int32_t slots, int32_t block_size) {
  auto& alloc = CpuAllocator::global();
  Qwen4Run run;
  run.model = &model;
  IGNIS_ASSIGN_OR_RETURN(run.cache, PagedKvCache::create(alloc, model.kv_cache_config(pages, block_size)));
  IGNIS_ASSIGN_OR_RETURN(run.pages, allocate_pages(run.cache, true));
#if !defined(IGNIS_DEBUG_POISON)
  // Invalid lanes participate in byte-for-byte snapshot comparisons in these tests.
  for (int32_t layer = 0; layer < run.cache.config().num_layers; ++layer) {
    for (const auto& region : {run.cache.k(layer), run.cache.v(layer), run.cache.index_k(layer)}) {
      std::fill_n(region.data_as<float>(), region.numel(), 0.f);
    }
  }
#endif
  IGNIS_ASSIGN_OR_RETURN(run.arena, Arena::create(alloc, model.arena_bytes()));
  IGNIS_ASSIGN_OR_RETURN(run.state, model.create_state_store(slots, alloc));
  IGNIS_ASSIGN_OR_RETURN(run.slot, run.state->acquire());
  return run;
}

Result<std::vector<float>> Qwen4Run::step(std::span<const int32_t> ids, std::span<const int32_t> indices,
                                         const Qwen4Trace& trace) {
  const auto vocab = model->config().vocab_size;
  std::vector<float> values(indices.size() * vocab);
  SingleBatch batch(ids, static_cast<int32_t>(state->tokens(slot)), pages, cache.config().block_size, indices);
  const auto out = view(values.data(), {static_cast<int64_t>(indices.size()), vocab});
  IGNIS_RETURN_IF_ERROR(model->forward_with_trace(batch.view(state.get(), &slot), cache, arena, out, trace));
  return values;
}

std::vector<int32_t> qwen4_prompt(int32_t length) {
  std::vector<int32_t> result(length);
  for (int32_t i = 0; i < length; ++i) result[i] = (19 + 73 * i) % 319;
  for (const auto i : {0, 5, 6, 17, 30}) if (i < length) result[i] = 319;
  return result;
}

namespace {
void append(std::vector<std::byte>& out, const TensorView& in) {
  const auto* begin = static_cast<const std::byte*>(in.data());
  out.insert(out.end(), begin, begin + in.nbytes());
}
}  // namespace

std::vector<std::byte> qwen4_state_bytes(const Qwen4TextConfig& cfg, const Qwen4StateStore& store,
                                        int32_t slot) {
  std::vector<std::byte> result;
  const auto append_slot = [&](const TensorView& in) {
    append(result, slot < 0 ? in : in.select(0, slot).value());
  };
  for (int32_t i = 0; i < cfg.count(Qwen4LayerKind::kLinearAttention); ++i) {
    append_slot(store.delta_S(i));
    append_slot(store.delta_conv(i));
  }
  for (size_t i = 0; i < cfg.ple_layer_ids.size(); ++i) {
    append_slot(store.ple_conv(i));
    append_slot(store.ple_ctx(i));
  }
  for (int32_t i = 0; i < cfg.count(Qwen4LayerKind::kIndexedAttention); ++i) append_slot(store.index_tail(i));
  return result;
}

std::vector<std::byte> qwen4_cache_bytes(const PagedKvCache& cache) {
  std::vector<std::byte> result;
  for (int32_t i = 0; i < cache.config().num_layers; ++i) {
    append(result, cache.k(i));
    append(result, cache.v(i));
    if (cache.config().index_dim) append(result, cache.index_k(i));
  }
  const auto validity = std::as_bytes(cache.slot_state());
  result.insert(result.end(), validity.begin(), validity.end());
  return result;
}

}  // namespace ignis::test
