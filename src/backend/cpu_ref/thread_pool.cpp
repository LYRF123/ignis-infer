#include "backend/cpu_ref/thread_pool.h"

#include <algorithm>

namespace ignis::detail {
namespace {
thread_local bool in_pool = false;
}

ThreadPool::ThreadPool(int32_t threads) {
  workers_.reserve(static_cast<size_t>(std::max(1, threads) - 1));
  for (int32_t i = 1; i < threads; ++i) {
    workers_.push_back({this, i});
    auto& worker = workers_.back();
    if (pthread_create(&worker.thread, nullptr, run_worker, &worker) != 0) {
      workers_.pop_back();
      break;
    }
    ++threads_;
  }
}

ThreadPool::~ThreadPool() {
  pthread_mutex_lock(&mutex_);
  stopping_ = true;
  pthread_cond_broadcast(&ready_);
  pthread_mutex_unlock(&mutex_);
  for (const auto& worker : workers_) pthread_join(worker.thread, nullptr);
  pthread_cond_destroy(&ready_);
  pthread_cond_destroy(&finished_);
  pthread_mutex_destroy(&mutex_);
  pthread_mutex_destroy(&dispatch_mutex_);
}

void ThreadPool::run_range(int32_t id, int64_t count, Task task) {
  const auto width = count / threads_;
  const auto extra = count % threads_;
  const auto first = width * id + std::min<int64_t>(id, extra);
  const auto last = first + width + (id < extra);
  if (first != last) {
    in_pool = true;
    task.invoke(task.context, first, last);
    in_pool = false;
  }
}

void* ThreadPool::run_worker(void* context) {
  auto& worker = *static_cast<Worker*>(context);
  auto& pool = *worker.pool;
  uint64_t seen = 0;
  pthread_mutex_lock(&pool.mutex_);
  while (!pool.stopping_) {
    while (!pool.stopping_ && seen == pool.generation_) {
      pthread_cond_wait(&pool.ready_, &pool.mutex_);
    }
    if (pool.stopping_) break;
    seen = pool.generation_;
    const auto task = pool.task_;
    const auto count = pool.count_;
    pthread_mutex_unlock(&pool.mutex_);
    pool.run_range(worker.id, count, task);
    pthread_mutex_lock(&pool.mutex_);
    if (--pool.pending_ == 0) pthread_cond_signal(&pool.finished_);
  }
  pthread_mutex_unlock(&pool.mutex_);
  return nullptr;
}

Status ThreadPool::dispatch(int64_t count, Task task) {
  if (in_pool) return failed_precondition("recursive thread pool dispatch");
  if (count < 0) return invalid_argument("negative thread pool range");
  if (!count) return {};
  if (threads_ == 1) {
    run_range(0, count, task);
    return {};
  }
  pthread_mutex_lock(&dispatch_mutex_);
  pthread_mutex_lock(&mutex_);
  task_ = task;
  count_ = count;
  pending_ = threads_ - 1;
  ++generation_;
  pthread_cond_broadcast(&ready_);
  pthread_mutex_unlock(&mutex_);
  run_range(0, count, task);
  pthread_mutex_lock(&mutex_);
  while (pending_ != 0) pthread_cond_wait(&finished_, &mutex_);
  pthread_mutex_unlock(&mutex_);
  pthread_mutex_unlock(&dispatch_mutex_);
  return {};
}

}  // namespace ignis::detail
