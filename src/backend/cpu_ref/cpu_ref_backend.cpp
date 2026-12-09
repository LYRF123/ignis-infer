#include "ignis/backend/cpu_ref_backend.h"

#include "backend/cpu_ref/qwen4/qwen4_ops_cpu.h"

namespace ignis {

CpuRefBackend::CpuRefBackend(const CpuRefOptions& options)
    : pool_(std::make_unique<detail::ThreadPool>(options.num_threads)),
      qwen4_(std::make_unique<detail::CpuRefQwen4Ops>(*this, *pool_)) {}
CpuRefBackend::~CpuRefBackend() = default;

std::string_view CpuRefBackend::name() const noexcept { return "cpu_ref"; }
Device CpuRefBackend::device() const noexcept { return Device::cpu(); }
Qwen4Ops* CpuRefBackend::qwen4_ops() noexcept { return qwen4_.get(); }

std::unique_ptr<Backend> make_cpu_ref_backend() {
  return std::make_unique<CpuRefBackend>();
}

std::unique_ptr<Backend> make_cpu_ref_backend(const CpuRefOptions& options) {
  return std::make_unique<CpuRefBackend>(options);
}

}  // namespace ignis
