#pragma once

#include <cstdint>
#include <string>

namespace ignis {

enum class DeviceType : uint8_t { kCpu = 0, kCuda = 1 };
struct Device {
  DeviceType type = DeviceType::kCpu;
  int16_t index = 0;
  static constexpr Device cpu() noexcept { return {}; }
  static constexpr Device cuda(int16_t i) noexcept { return {DeviceType::kCuda, i}; }
  friend constexpr bool operator==(Device, Device) noexcept = default;
  std::string to_string() const;                       // "cpu:0" / "cuda:1"
};

}  // namespace ignis
