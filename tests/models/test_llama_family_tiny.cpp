#include <algorithm>
#include <cstring>
#include <numeric>

#include "ignis/backend/cpu_ref_backend.h"
#include "support/tiny_fixtures.h"

namespace ignis::test {
namespace {

void expect_identical(std::span<const float> a, std::span<const float> b) {
  ASSERT_EQ(a.size(), b.size());
  EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size_bytes()), 0);
}

TEST(LlamaFamily, BitwiseAcrossChunkingPagingAndBatching) {
  ScopedTempDir dir;
  CpuRefBackend backend;
  constexpr int32_t bs = 4;
  for (const auto arch : {TinyArch::kLlama, TinyArch::kQwen2, TinyArch::kQwen3}) {
    for (const auto dtype : {DType::kF32, DType::kBF16}) {
      for (const bool sharded : {false, true}) {
        SCOPED_TRACE(str_cat("arch=", static_cast<int>(arch), " dtype=", dtype_name(dtype), " shards=", sharded));
        const auto path = dir.path() / str_cat(static_cast<int>(arch), "-", dtype_name(dtype), sharded);
        const auto written = write_tiny_model(path, {arch, dtype, 0x1915, sharded});
        ASSERT_TRUE(written.ok()) << written;
        auto model = LlamaFamilyModel::load_from_dir(path, backend, {16, 2, 32});
        ASSERT_TRUE(model.ok()) << model.status();
        const int32_t ids[] = {1, 27, 120, 8, 9, 16, 29, 44, 15};
        const int32_t full[] = {9}, steps[] = {3, 1, 1, 1, 1, 1, 1}, parts[] = {2, 3, 4};
        auto reference = forward_chunks(**model, ids, full, bs);
        ASSERT_TRUE(reference.ok()) << reference.status();
        for (const auto split : {std::span<const int32_t>(full), std::span<const int32_t>(steps),
                                 std::span<const int32_t>(parts)}) {
          for (bool shuffled : {false, true}) {
            auto result = forward_chunks(**model, ids, split, bs, shuffled);
            ASSERT_TRUE(result.ok()) << result.status();
            expect_identical(*result, *reference);
          }
        }

        const int32_t extra[] = {65, 34, 31, 25, 80};
        const int32_t extra_length[] = {5};
        auto second = forward_chunks(**model, extra, extra_length, bs);
        ASSERT_TRUE(second.ok()) << second.status();
        std::vector<int32_t> input(std::begin(ids), std::end(ids));
        input.insert(input.end(), std::begin(extra), std::end(extra));
        auto& alloc = CpuAllocator::global();
        auto cache = PagedKvCache::create(alloc, (*model)->kv_cache_config(6, bs)).value();
        const auto pages = allocate_pages(cache, true).value();
        std::vector<int32_t> pos(input.size()), slots(input.size()), gather(input.size());
        std::iota(gather.begin(), gather.end(), 0);
        int32_t starts[] = {0, 9, 14}, lengths[] = {9, 5};
        for (size_t i = 0; i < input.size(); ++i) {
          const int seq = i < 9 ? 0 : 1;
          pos[i] = static_cast<int32_t>(i) - starts[seq];
          slots[i] = pages[seq * 3 + pos[i] / bs] * bs + pos[i] % bs;
        }
        AttentionMetadata meta{2, 14, 9, 9, view(starts, {3}), view(lengths, {2}),
            view(pages.data(), {2, 3}), view(slots.data(), {14}), view(pos.data(), {14})};
        ForwardBatch batch{view(input.data(), {14}), meta, view(gather.data(), {14})};
        const auto vocab = (*model)->config().vocab_size;
        std::vector<float> logits(14 * vocab);
        auto arena = Arena::create(alloc, (*model)->arena_bytes()).value();
        ASSERT_TRUE(arena.allocate(13).ok());
        const size_t mark = arena.used();
        const auto out = view(logits.data(), {14, vocab});
        const auto status = (*model)->forward(batch, cache, arena, out);
        ASSERT_TRUE(status.ok()) << status;
        EXPECT_EQ(arena.used(), mark);
        EXPECT_LE(arena.high_water(), (*model)->arena_bytes());
        expect_identical(std::span(logits).first(9 * vocab), *reference);
        expect_identical(std::span(logits).subspan(9 * vocab), *second);
        batch.attn.num_tokens = 17;
        EXPECT_EQ((*model)->forward(batch, cache, arena, out).code(), StatusCode::kInvalidArgument);
        batch.attn.num_tokens = 14;
        lengths[0] = 33;
        EXPECT_EQ((*model)->forward(batch, cache, arena, out).code(), StatusCode::kOutOfRange);
        lengths[0] = 9;
        batch.attn.num_seqs = 3;
        EXPECT_EQ((*model)->forward(batch, cache, arena, out).code(), StatusCode::kInvalidArgument);
        EXPECT_EQ(arena.used(), mark);
      }
    }
  }
}

TEST(LlamaFamily, MissingWeightAndWrongShape) {
  ScopedTempDir dir;
  CpuRefBackend backend;
  ASSERT_TRUE(write_tiny_model(dir.path(), {}).ok());
  auto cfg = ModelConfig::from_file(dir.path() / "config.json").value();
  const RuntimeLimits limits{16, 1, 32};
  auto correct = WeightStore::open_dir(dir.path()).value();
  cfg.tie_word_embeddings = false;
  EXPECT_EQ(LlamaFamilyModel::load(cfg, correct, backend, limits).status().code(), StatusCode::kNotFound);
  cfg.tie_word_embeddings = true;
  cfg.hidden_size = 32;
  EXPECT_EQ(LlamaFamilyModel::load(cfg, correct, backend, limits).status().code(),
            StatusCode::kInvalidArgument);
}

TEST(LlamaFamily, SharesReadOnlyPrefixes) {
  ScopedTempDir dir;
  CpuRefBackend backend;
  ASSERT_TRUE(write_tiny_model(dir.path(), {}).ok());
  auto model = LlamaFamilyModel::load_from_dir(dir.path(), backend, {4, 2, 4}).value();
  auto& alloc = CpuAllocator::global();
  auto kv = PagedKvCache::create(alloc, model->kv_cache_config(3, 1)).value();
  const auto pages = allocate_pages(kv, false).value();
  auto arena = Arena::create(alloc, model->arena_bytes()).value();
  const auto vocab = model->config().vocab_size;
  std::vector<float> logits(2 * vocab);
  const int32_t prefix[] = {7}, gather[] = {0, 1};
  SingleBatch seed(prefix, 0, std::span(pages).first(1), 1, std::span(gather).first(1));
  ASSERT_TRUE(model->forward(seed.view(), kv, arena, view(logits.data(), {1, vocab})).ok());

  int32_t ids[] = {8, 9}, query_start[] = {0, 1, 2}, lengths[] = {2, 2};
  int32_t tables[] = {pages[0], pages[1], pages[0], pages[2]};
  int32_t slots[] = {pages[1], pages[2]}, positions[] = {1, 1};
  ForwardBatch batch{view(ids, {2}), {2, 2, 1, 2, view(query_start, {3}),
      view(lengths, {2}), view(tables, {2, 2}), view(slots, {2}), view(positions, {2})},
      view(gather, {2})};
  const auto status = model->forward(batch, kv, arena, view(logits.data(), {2, vocab}));
  ASSERT_TRUE(status.ok()) << status;
  for (int seq = 0; seq < 2; ++seq) {
    const int32_t full[] = {prefix[0], ids[seq]}, count[] = {2};
    auto expected = forward_chunks(*model, full, count, 1);
    ASSERT_TRUE(expected.ok()) << expected.status();
    expect_identical(std::span(logits).subspan(seq * vocab, vocab),
                     std::span(*expected).last(vocab));
  }
}

TEST(LlamaFamily, RejectsAliasedWritesBeforeTouchingCache) {
  ScopedTempDir dir;
  CpuRefBackend backend;
  ASSERT_TRUE(write_tiny_model(dir.path(), {}).ok());
  auto model = LlamaFamilyModel::load_from_dir(dir.path(), backend, {4, 2, 4}).value();
  auto& alloc = CpuAllocator::global();
  auto kv = PagedKvCache::create(alloc, model->kv_cache_config(2, 1)).value();
  const auto pages = allocate_pages(kv, false).value();
  auto arena = Arena::create(alloc, model->arena_bytes()).value();
  const auto vocab = model->config().vocab_size;
  std::vector<float> logits(2 * vocab, -1.f);
  const auto out = view(logits.data(), {2, vocab});
  for (int layer = 0; layer < kv.config().num_layers; ++layer) {
    for (const auto& cache : {kv.k(layer), kv.v(layer)}) {
      std::fill_n(cache.data_as<float>(), cache.numel(), -9.f);
    }
  }

  int32_t ids[] = {7, 8}, gather[] = {0, 1}, starts[] = {0, 1, 2}, lengths[] = {1, 1};
  int32_t tables[] = {pages[0], pages[0], pages[0], pages[1]};
  int32_t slots[] = {pages[0], pages[0]}, positions[] = {0, 0};
  ForwardBatch batch{view(ids, {2}), {2, 2, 1, 1, view(starts, {3}), view(lengths, {2}),
      view(tables, {2, 2}), view(slots, {2}), view(positions, {2})}, view(gather, {2})};
  EXPECT_EQ(model->forward(batch, kv, arena, out).code(), StatusCode::kInvalidArgument);

  // A write collides with the other sequence's context even with unique write slots.
  lengths[1] = 2;
  batch.attn.max_seq_len = 2;
  slots[1] = pages[1];
  positions[1] = 1;
  EXPECT_EQ(model->forward(batch, kv, arena, out).code(), StatusCode::kInvalidArgument);

  const int32_t repeated[] = {pages[0], pages[0]};
  SingleBatch repeated_writes(ids, 0, repeated, 1, gather);
  EXPECT_EQ(model->forward(repeated_writes.view(), kv, arena, out).code(),
            StatusCode::kInvalidArgument);
  SingleBatch repeated_context{std::span<const int32_t>(ids).last(1), 1, repeated, 1,
                               std::span<const int32_t>(gather).first(1)};
  EXPECT_EQ(model->forward(repeated_context.view(), kv, arena,
                          view(logits.data(), {1, vocab})).code(), StatusCode::kInvalidArgument);
  EXPECT_TRUE(std::all_of(logits.begin(), logits.end(), [](float x) { return x == -1.f; }));
  for (int layer = 0; layer < kv.config().num_layers; ++layer) {
    for (const auto& cache : {kv.k(layer), kv.v(layer)}) {
      const auto* values = cache.data_as<float>();
      EXPECT_TRUE(std::all_of(values, values + cache.numel(), [](float x) { return x == -9.f; }));
    }
  }
}

TEST(LlamaFamily, RequiresInitializedSlotsAndClearsValidityOnRecycle) {
  ScopedTempDir dir;
  CpuRefBackend backend;
  ASSERT_TRUE(write_tiny_model(dir.path(), {}).ok());
  auto model = LlamaFamilyModel::load_from_dir(dir.path(), backend, {2, 1, 2}).value();
  auto& alloc = CpuAllocator::global();
  auto kv = PagedKvCache::create(alloc, model->kv_cache_config(2, 1)).value();
  const auto pages = allocate_pages(kv, false).value();
  auto arena = Arena::create(alloc, model->arena_bytes()).value();
  const auto vocab = model->config().vocab_size;
  std::vector<float> logits(vocab);
  const auto out = view(logits.data(), {1, vocab});
  const int32_t ids[] = {7}, gather[] = {0};
  SingleBatch seed(ids, 0, pages, 1, gather);
  SingleBatch decode(ids, 1, pages, 1, gather);
  seed.slots[0] = -1;
  EXPECT_EQ(model->forward(seed.view(), kv, arena, out).code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(model->forward(decode.view(), kv, arena, out).code(), StatusCode::kInvalidArgument);

  seed.slots[0] = pages[0];
  ASSERT_TRUE(model->forward(seed.view(), kv, arena, out).ok());
  const auto expected = logits;
  seed.slots[0] = -1;
  ASSERT_TRUE(model->forward(seed.view(), kv, arena, out).ok());
  expect_identical(logits, expected);
  ASSERT_TRUE(model->forward(decode.view(), kv, arena, out).ok());

  ASSERT_TRUE(kv.free_block(pages[0]).ok());
  ASSERT_EQ(kv.allocate_block().value(), pages[0]);
  EXPECT_EQ(model->forward(seed.view(), kv, arena, out).code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(model->forward(decode.view(), kv, arena, out).code(), StatusCode::kInvalidArgument);
}

TEST(LlamaFamily, MaxShapeFitsArenaBudgetAtUnalignedEntry) {
  ScopedTempDir dir;
  CpuRefBackend backend;
  ASSERT_TRUE(write_tiny_model(dir.path(), {}).ok());
  auto model = LlamaFamilyModel::load_from_dir(dir.path(), backend, {16, 1, 32}).value();
  auto& alloc = CpuAllocator::global();
  auto kv = PagedKvCache::create(alloc, model->kv_cache_config(2, 16)).value();
  const auto pages = allocate_pages(kv, false).value();
  auto arena = Arena::create(alloc, model->arena_bytes() + 1).value();
  ASSERT_TRUE(arena.allocate(1).ok());
  int32_t ids[16]{}, gather[16];
  std::iota(std::begin(gather), std::end(gather), 0);
  const auto vocab = model->config().vocab_size;
  std::vector<float> logits(16 * vocab);
  const auto out = view(logits.data(), {16, vocab});
  for (int32_t context : {0, 16}) {
    SingleBatch batch(ids, context, pages, 16, gather);
    const auto status = model->forward(batch.view(), kv, arena, out);
    ASSERT_TRUE(status.ok()) << status;
    EXPECT_EQ(arena.used(), 1u);
  }
}

}  // namespace
}  // namespace ignis::test
