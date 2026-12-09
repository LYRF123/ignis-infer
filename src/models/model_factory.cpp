#include "ignis/models/model_factory.h"

#include <new>

#include "ignis/models/llama_family.h"
#include "ignis/models/qwen4_model.h"
#include "ignis/models/qwen4_weights.h"
#include "models/loader/json_util.h"

namespace ignis {
namespace {

Result<std::vector<int32_t>> generation_eos(const std::filesystem::path& path) {
  auto text = detail::read_text(path);
  if (!text.ok()) {
    if (text.status().code() == StatusCode::kNotFound) return std::vector<int32_t>{};
    return text.status();
  }
  try {
    const auto json = nlohmann::json::parse(*text, nullptr, false);
    if (!json.is_object()) return data_loss("invalid generation_config.json");
    const auto pos = json.find("eos_token_id");
    if (pos == json.end() || pos->is_null()) return std::vector<int32_t>{};
    const auto read_id = [](const nlohmann::json& item) -> Result<int32_t> {
      int64_t id;
      if (!detail::json_i64(item, id) || id < 0 || id > INT32_MAX) return data_loss("invalid generation EOS id");
      return static_cast<int32_t>(id);
    };
    std::vector<int32_t> ids;
    if (pos->is_array()) {
      for (const auto& item : *pos) {
        IGNIS_ASSIGN_OR_RETURN(auto id, read_id(item));
        ids.push_back(id);
      }
    } else {
      IGNIS_ASSIGN_OR_RETURN(auto id, read_id(*pos));
      ids.push_back(id);
    }
    return ids;
  } catch (const std::exception& error) {
    return data_loss(str_cat("cannot parse generation_config.json: ", error.what()));
  }
}

}  // namespace

Result<std::unique_ptr<Qwen4Model>> Qwen4Model::load_from_dir(const std::filesystem::path& dir,
    Backend& backend, const RuntimeLimits& limits) try {
  IGNIS_ASSIGN_OR_RETURN(const auto cfg, Qwen4Config::from_file(dir / "config.json"));
  IGNIS_ASSIGN_OR_RETURN(auto eos, generation_eos(dir / "generation_config.json"));
  IGNIS_ASSIGN_OR_RETURN(auto store, WeightStore::open_dir(dir, kQwen4WeightFilter));
  return load(cfg, std::move(store), backend, limits, std::move(eos));
} catch (const std::bad_alloc&) {
  return resource_exhausted("cannot allocate Qwen4 model from directory");
} catch (const std::exception& error) {
  return data_loss(str_cat("cannot load Qwen4 model: ", error.what()));
}

Result<std::unique_ptr<CausalLM>> load_causal_lm(const std::filesystem::path& dir,
                                                Backend& backend, const RuntimeLimits& limits) try {
  IGNIS_ASSIGN_OR_RETURN(const auto text, detail::read_text(dir / "config.json"));
  const auto json = nlohmann::json::parse(text, nullptr, false);
  const auto type = json.is_object() ? json.find("model_type") : json.end();
  if (type != json.end() && (*type == "qwen4_moe" || *type == "qwen4_moe_text")) {
    IGNIS_ASSIGN_OR_RETURN(auto model, Qwen4Model::load_from_dir(dir, backend, limits));
    return std::unique_ptr<CausalLM>(std::move(model));
  }
  IGNIS_ASSIGN_OR_RETURN(auto model, LlamaFamilyModel::load_from_dir(dir, backend, limits));
  return std::unique_ptr<CausalLM>(std::move(model));
} catch (const std::bad_alloc&) {
  return resource_exhausted("cannot allocate model");
} catch (const std::exception& error) {
  return data_loss(str_cat("cannot load model configuration: ", error.what()));
}

}  // namespace ignis
