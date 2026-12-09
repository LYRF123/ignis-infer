#pragma once

#include "ignis/backend/backend.h"
#include "ignis/models/causal_lm.h"

namespace ignis {

Result<std::unique_ptr<CausalLM>> load_causal_lm(const std::filesystem::path& dir,
                                                Backend& backend, const RuntimeLimits& limits);

}  // namespace ignis
