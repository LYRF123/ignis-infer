#pragma once

#include <cstdint>
#include "ignis/core/result.h"

namespace ignis {

enum class LogLevel : uint8_t { kTrace, kDebug, kInfo, kWarn, kError, kFatal };
void set_log_level(LogLevel level) noexcept;
LogLevel log_level() noexcept;                       // init once from $IGNIS_LOG_LEVEL (trace|debug|info|warn|error), default info
Result<LogLevel> parse_log_level(std::string_view s);
inline bool log_enabled(LogLevel l) noexcept { return l >= log_level(); }
void log_message(LogLevel level, const char* file, int line, std::string_view msg);
// line: "[W 2026-12-06T10:00:00.123Z 12345 llama_family.cpp:42] msg\n"; UTC via clock_gettime+gmtime_r;
// tid via syscall(SYS_gettid); one ::write(2, …) per line under a mutex. kFatal → abort().
#define IGNIS_LOG(level, ...)                                                        \
  do { if (::ignis::log_enabled(::ignis::LogLevel::level))                            \
         ::ignis::log_message(::ignis::LogLevel::level, __FILE__, __LINE__,           \
                              ::ignis::str_cat(__VA_ARGS__)); } while (0)
// Usage: IGNIS_LOG(kInfo, "loaded ", n, " tensors");

}  // namespace ignis
