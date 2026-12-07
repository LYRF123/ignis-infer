#pragma once

#include <cstdint>
#include <iosfwd>
#include <string>
#include <string_view>

namespace ignis {

enum class StatusCode : uint8_t {
  kOk = 0, kInvalidArgument = 1, kNotFound = 2, kOutOfRange = 3, kResourceExhausted = 4,
  kUnimplemented = 5, kInternal = 6, kIoError = 7, kDataLoss = 8, kFailedPrecondition = 9 };
std::string_view status_code_name(StatusCode code) noexcept;   // "OK", "INVALID_ARGUMENT", ...

class [[nodiscard]] Status {
 public:
  Status() noexcept = default;                       // OK; never allocates
  Status(StatusCode code, std::string message);      // IGNIS_CHECK(code != kOk)
  static Status OK() noexcept { return Status(); }
  bool ok() const noexcept { return code_ == StatusCode::kOk; }
  StatusCode code() const noexcept { return code_; }
  const std::string& message() const noexcept { return message_; }
  std::string to_string() const;                     // "OK" | "NOT_FOUND: msg"
  Status& with_context(std::string_view ctx);        // message = ctx + ": " + message; no-op if ok
  friend bool operator==(const Status&, const Status&) = default;
 private:
  StatusCode code_ = StatusCode::kOk;
  std::string message_;
};
Status invalid_argument(std::string m);  Status not_found(std::string m);
Status out_of_range(std::string m);      Status resource_exhausted(std::string m);
Status unimplemented(std::string m);     Status internal_error(std::string m);
Status io_error(std::string m);          Status data_loss(std::string m);
Status failed_precondition(std::string m);
std::ostream& operator<<(std::ostream& os, const Status& s);

}  // namespace ignis
