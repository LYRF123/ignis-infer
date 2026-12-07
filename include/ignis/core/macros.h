#pragma once

#include <string_view>
#include <utility>

#include "ignis/core/str_cat.h"

#define IGNIS_CONCAT_INNER(a, b) a##b
#define IGNIS_CONCAT(a, b) IGNIS_CONCAT_INNER(a, b)
#define IGNIS_RETURN_IF_ERROR(expr)                                   \
  do {                                                                \
    ::ignis::Status _ignis_st = (expr);                               \
    if (!_ignis_st.ok()) [[unlikely]] return _ignis_st;               \
  } while (0)
#define IGNIS_ASSIGN_OR_RETURN(lhs, rexpr) \
  IGNIS_ASSIGN_OR_RETURN_IMPL(IGNIS_CONCAT(_ignis_res_, __LINE__), lhs, rexpr)
#define IGNIS_ASSIGN_OR_RETURN_IMPL(tmp, lhs, rexpr)                  \
  auto tmp = (rexpr);                                                 \
  if (!tmp.ok()) [[unlikely]] return std::move(tmp).status();         \
  lhs = std::move(tmp).value()
namespace ignis::detail {
[[noreturn]] void check_fail(const char* cond, const char* file, int line, std::string_view msg);
}
#define IGNIS_CHECK(cond) \
  do { if (!(cond)) [[unlikely]] ::ignis::detail::check_fail(#cond, __FILE__, __LINE__, {}); } while (0)
#define IGNIS_CHECK_MSG(cond, ...) \
  do { if (!(cond)) [[unlikely]] ::ignis::detail::check_fail(#cond, __FILE__, __LINE__, \
       ::ignis::str_cat(__VA_ARGS__)); } while (0)
#ifdef NDEBUG
#define IGNIS_DCHECK(cond) ((void)sizeof(!(cond)))
#else
#define IGNIS_DCHECK(cond) IGNIS_CHECK(cond)
#endif
