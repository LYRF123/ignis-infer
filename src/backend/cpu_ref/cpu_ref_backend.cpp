#include "ignis/backend/cpu_ref_backend.h"

namespace ignis {

std::string_view CpuRefBackend::name() const noexcept { return "cpu_ref"; }
Device CpuRefBackend::device() const noexcept { return Device::cpu(); }

std::unique_ptr<Backend> make_cpu_ref_backend() { return std::make_unique<CpuRefBackend>(); }

}  // namespace ignis
