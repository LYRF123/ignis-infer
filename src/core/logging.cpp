#include "ignis/core/logging.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <iterator>
#include <mutex>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif

namespace ignis {
namespace {
constexpr std::string_view kLevels[] = {"trace", "debug", "info", "warn", "error"};

std::atomic<LogLevel>& threshold() noexcept {
  static std::atomic<LogLevel> level([] {
    const char* env = std::getenv("IGNIS_LOG_LEVEL");
    if (env) {
      for (size_t i = 0; i < std::size(kLevels); ++i) {
        if (kLevels[i] == env) return static_cast<LogLevel>(i);
      }
    }
    return LogLevel::kInfo;
  }());
  return level;
}
}  // namespace

void set_log_level(LogLevel level) noexcept { threshold().store(level, std::memory_order_relaxed); }
LogLevel log_level() noexcept { return threshold().load(std::memory_order_relaxed); }
Result<LogLevel> parse_log_level(std::string_view s) {
  for (size_t i = 0; i < std::size(kLevels); ++i) {
    if (kLevels[i] == s) return static_cast<LogLevel>(i);
  }
  return invalid_argument(str_cat("unknown log level ", s));
}
void log_message(LogLevel level, const char* file, int line, std::string_view msg) {
  timespec time{};
  ::clock_gettime(CLOCK_REALTIME, &time);
  std::tm utc{};
  ::gmtime_r(&time.tv_sec, &utc);
  char date[32]{};
  std::strftime(date, sizeof(date), "%Y-%m-%dT%H:%M:%S", &utc);
  char millis[16]{};
  std::snprintf(millis, sizeof(millis), "%03d", static_cast<int>(time.tv_nsec / 1000000));
#if defined(__linux__)
  const auto tid = ::syscall(SYS_gettid);
#else
  const auto tid = ::getpid();
#endif
  std::string_view basename(file);
  const auto slash = basename.rfind('/');
  if (slash != std::string_view::npos) basename.remove_prefix(slash + 1);
  const auto text = str_cat("[", "TDIWEF"[static_cast<unsigned>(level)], " ", date, ".", millis,
                            "Z ", tid, " ", basename, ":", line, "] ", msg, "\n");
  {
    static std::mutex mutex;
    const std::lock_guard<std::mutex> lock(mutex);
    (void)::write(STDERR_FILENO, text.data(), text.size());
  }
  if (level == LogLevel::kFatal) std::abort();
}
namespace detail {
[[noreturn]] void check_fail(const char* cond, const char* file, int line, std::string_view msg) {
  log_message(LogLevel::kFatal, file, line, str_cat("Check failed: ", cond, " ", msg));
  std::abort();
}
}  // namespace detail
}  // namespace ignis
