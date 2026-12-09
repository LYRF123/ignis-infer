#pragma once

#include <pthread.h>

#include <type_traits>
#include <vector>

#include "ignis/core/status.h"

namespace ignis::detail {

class ThreadPool {
 public:
  explicit ThreadPool(int32_t threads);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;
  int32_t size() const noexcept { return threads_; }

  template <class Fn>
  Status parallel_for(int64_t count, const Fn& fn) {
    return dispatch(count, {&fn, [](const void* context, int64_t first, int64_t last) {
      (*static_cast<const Fn*>(context))(first, last);
    }});
  }

 private:
  struct Task {
    const void* context = nullptr;
    void (*invoke)(const void*, int64_t, int64_t) = nullptr;
  };
  struct Worker {
    ThreadPool* pool;
    int32_t id;
    pthread_t thread{};
  };
  static void* run_worker(void* worker);
  void run_range(int32_t id, int64_t count, Task task);
  Status dispatch(int64_t count, Task task);

  pthread_mutex_t dispatch_mutex_ = PTHREAD_MUTEX_INITIALIZER;
  pthread_mutex_t mutex_ = PTHREAD_MUTEX_INITIALIZER;
  pthread_cond_t ready_ = PTHREAD_COND_INITIALIZER;
  pthread_cond_t finished_ = PTHREAD_COND_INITIALIZER;
  std::vector<Worker> workers_;
  Task task_;
  uint64_t generation_ = 0;
  int64_t count_ = 0;
  int32_t threads_ = 1;
  int32_t pending_ = 0;
  bool stopping_ = false;
};

}  // namespace ignis::detail
