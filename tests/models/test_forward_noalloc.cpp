#include <atomic>
#include <cstdlib>
#include <new>

#include "backend/cpu_ref/thread_pool.h"
#include "ignis/backend/cpu_ref_backend.h"
#include "support/tiny_fixtures.h"

namespace {

std::atomic<bool> count_allocations{false};
std::atomic<size_t> allocations{0};

[[gnu::noinline]] void* allocate(size_t size, size_t alignment) noexcept {
  if (count_allocations) ++allocations;
  if (size == 0) size = 1;
  if (alignment == 0) return std::malloc(size);
  void* data = nullptr;
  return ::posix_memalign(&data, alignment, size) == 0 ? data : nullptr;
}
[[gnu::noinline]] void release(void* data) noexcept { std::free(data); }

void* required(size_t size, size_t alignment) {
  if (auto* data = allocate(size, alignment)) return data;
  throw std::bad_alloc();
}

}  // namespace

void* operator new(size_t n) { return required(n, 0); }
void* operator new[](size_t n) { return required(n, 0); }
void* operator new(size_t n, std::align_val_t a) { return required(n, static_cast<size_t>(a)); }
void* operator new[](size_t n, std::align_val_t a) { return required(n, static_cast<size_t>(a)); }
void* operator new(size_t n, const std::nothrow_t&) noexcept { return allocate(n, 0); }
void* operator new[](size_t n, const std::nothrow_t&) noexcept { return allocate(n, 0); }
void* operator new(size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
  return allocate(n, static_cast<size_t>(a));
}
void* operator new[](size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
  return allocate(n, static_cast<size_t>(a));
}
void operator delete(void* p) noexcept { release(p); }
void operator delete[](void* p) noexcept { release(p); }
void operator delete(void* p, size_t) noexcept { release(p); }
void operator delete[](void* p, size_t) noexcept { release(p); }
void operator delete(void* p, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release(p); }
void operator delete(void* p, size_t, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, size_t, std::align_val_t) noexcept { release(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { release(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { release(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { release(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { release(p); }

namespace ignis::test {
namespace {

TEST(ForwardNoAlloc, PrefillAndDecodeEveryArchitecture) {
  ScopedTempDir dir;
  CpuRefBackend backend;
  auto& alloc = CpuAllocator::global();
  for (const auto arch : {TinyArch::kLlama, TinyArch::kQwen2, TinyArch::kQwen3}) {
    const auto path = dir.path() / std::to_string(static_cast<int>(arch));
    ASSERT_TRUE(write_tiny_model(path, {arch}).ok());
    auto model = LlamaFamilyModel::load_from_dir(path, backend, {7, 1, 16}).value();
    auto arena = Arena::create(alloc, model->arena_bytes()).value();
    auto cache = PagedKvCache::create(alloc, model->kv_cache_config(2, 4)).value();
    const auto pages = allocate_pages(cache).value();
    const int32_t input[] = {1, 4, 7, 24, 32, 12, 98, 13};
    float output[320]{};
    for (int32_t start : {0, 7}) {
      const int32_t count = start == 0 ? 7 : 1;
      const int32_t last = count - 1;
      SingleBatch storage({input + start, static_cast<size_t>(count)}, start, pages, 4, {&last, 1});
      const auto batch = storage.view();
      const auto logits = view(output, {1, 320});
      allocations = 0;
      count_allocations = true;
      const auto status = model->forward(batch, cache, arena, logits);
      count_allocations = false;
      ASSERT_TRUE(status.ok()) << status;
      EXPECT_EQ(allocations.load(), 0u);
      EXPECT_EQ(arena.used(), 0u);
    }
  }
}

TEST(ForwardNoAlloc, Qwen4PrefillChunkDecode) {
  ScopedTempDir dir;
  ASSERT_TRUE(write_tiny_qwen4_model(dir.path()).ok());
  const auto ids = qwen4_prompt(17);
  for (const auto threads : {1, 4}) {
    CpuRefBackend backend({threads});
    auto model = Qwen4Model::load_from_dir(dir.path(), backend, {13, 1, 17}).value();
    auto run = Qwen4Run::create(*model, 5, 1, 4).value();
    int32_t offset = 0;
    for (const auto count : {13, 3, 1}) {
      const auto last = count - 1;
      SingleBatch storage{std::span<const int32_t>(ids).subspan(offset, count), offset, run.pages,
                          4, {&last, 1}};
      auto batch = storage.view(run.state.get(), &run.slot);
      float output[320]{};
      const auto logits = view(output, {1, 320});
      allocations = 0;
      count_allocations = true;
      const auto status = model->forward(batch, run.cache, run.arena, logits);
      count_allocations = false;
      ASSERT_TRUE(status.ok()) << status;
      EXPECT_EQ(allocations.load(), 0u);
      EXPECT_EQ(run.arena.used(), 0u);
      offset += count;
    }
  }
}

TEST(ThreadPool, DispatchDoesNotAllocate) {
  detail::ThreadPool pool(4);
  std::atomic<int64_t> visits{0};
  allocations = 0;
  count_allocations = true;
  const auto result = pool.parallel_for(100, [&](int64_t first, int64_t last) { visits += last - first; });
  count_allocations = false;
  EXPECT_TRUE(result.ok());
  EXPECT_EQ(visits.load(), 100);
  EXPECT_EQ(allocations.load(), 0u);
}

}  // namespace
}  // namespace ignis::test
