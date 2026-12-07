#pragma once

#include "models/loader/json_util.h"

namespace ignis::detail {

Status write_synthetic_json(const std::filesystem::path& path, const nlohmann::json& document);
nlohmann::json build_synthetic_tokenizer(bool qwen4);

}  // namespace ignis::detail
