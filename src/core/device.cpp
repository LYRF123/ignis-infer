#include "ignis/core/device.h"

#include "ignis/core/str_cat.h"

namespace ignis {

std::string Device::to_string() const {
  return str_cat(type == DeviceType::kCpu ? "cpu:" : "cuda:", index);
}

}  // namespace ignis
