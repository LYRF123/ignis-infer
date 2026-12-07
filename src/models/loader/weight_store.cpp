#include "ignis/models/weight_store.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <set>

#include "ignis/core/logging.h"
#include "models/loader/json_util.h"

namespace ignis {

Result<std::shared_ptr<const WeightStore>> WeightStore::open_dir(const std::filesystem::path& dir) {
  return open_dir(dir, {});
}

Result<std::shared_ptr<const WeightStore>> WeightStore::open_dir(
    const std::filesystem::path& dir, const WeightFilter& filter) {
  const auto index_path = dir / "model.safetensors.index.json";
  std::error_code ec;
  const bool has_index = std::filesystem::exists(index_path, ec);
  if (ec) return io_error(str_cat(index_path.string(), ": ", ec.message()));
  if (!has_index) {
    const std::filesystem::path path = dir / "model.safetensors";
    return open_impl({&path, 1}, nullptr, filter);
  }
  IGNIS_ASSIGN_OR_RETURN(auto source, detail::read_text(index_path));
  using nlohmann::json;
  try {
    bool duplicate = false;
    std::vector<std::set<std::string, std::less<>>> object_keys;
    const auto on_parse = [&](int, json::parse_event_t event, json& value) {
      if (event == json::parse_event_t::object_start) object_keys.emplace_back();
      if (event == json::parse_event_t::object_end && !object_keys.empty()) object_keys.pop_back();
      if (event == json::parse_event_t::key && !object_keys.empty() &&
          !object_keys.back().emplace(value.get_ref<const std::string&>()).second) {
        duplicate = true;
      }
      return true;
    };
    const auto index = json::parse(source, on_parse, false);
    if (!index.is_object() || !index.contains("weight_map") || !index["weight_map"].is_object()) {
      return data_loss(str_cat(index_path.string(), ": invalid weight_map"));
    }
    if (duplicate) {
      return data_loss(str_cat(index_path.string(), ": duplicate JSON key in index"));
    }
    std::set<std::filesystem::path> unique_paths;
    std::map<std::string, std::filesystem::path> entries;
    for (const auto& [name, value] : index["weight_map"].items()) {
      if (!value.is_string()) return data_loss(str_cat(index_path.string(), ": ", name));
      const auto& file = value.get_ref<const std::string&>();
      if (file.empty() || file == "." || file.find('/') != std::string::npos ||
          file.find('\\') != std::string::npos || file.find("..") != std::string::npos ||
          file.find('\0') != std::string::npos) {
        return invalid_argument(str_cat(index_path.string(), ": invalid shard filename ", file));
      }
      auto path = dir / file;
      unique_paths.insert(path);
      entries.emplace(name, std::move(path));
    }
    const std::vector<std::filesystem::path> paths(unique_paths.begin(), unique_paths.end());
    if (paths.empty()) return data_loss(str_cat(index_path.string(), ": empty weight_map"));
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) return io_error(str_cat(dir.string(), ": ", std::strerror(errno)));
    struct Directory {
      int fd;
      ~Directory() { ::close(fd); }
    } directory{fd};
    return open_impl(paths, &entries, filter, directory.fd);
  } catch (const json::exception& e) {
    return data_loss(str_cat(index_path.string(), ": ", e.what()));
  }
}
Result<std::shared_ptr<const WeightStore>> WeightStore::open_files(
    std::span<const std::filesystem::path> files) {
  if (files.empty()) return invalid_argument("no weight files");
  return open_impl(files, nullptr, {});
}
Result<std::shared_ptr<const WeightStore>> WeightStore::open_impl(
    std::span<const std::filesystem::path> paths,
    const std::map<std::string, std::filesystem::path>* index, const WeightFilter& filter, int model_fd) {
  auto store = std::make_shared<WeightStore>();
  std::map<std::string, std::filesystem::path> actual;
  std::set<std::filesystem::path> opened;
  for (const auto& path : paths) {
    if (!opened.insert(path).second) continue;
    IGNIS_ASSIGN_OR_RETURN(auto shard, model_fd >= 0 ? SafetensorsFile::open_shard(model_fd, path)
                                                    : SafetensorsFile::open(path));
    bool keep_shard = false;
    for (const auto& info : shard.tensors()) {
      if (!actual.emplace(info.name, path).second) {
        return data_loss(str_cat(path.string(), ": duplicate tensor ", info.name));
      }
      if (std::any_of(filter.skip_prefixes.begin(), filter.skip_prefixes.end(),
                      [&](const std::string& prefix) { return info.name.starts_with(prefix); })) {
        store->skipped_.push_back(info.name);
        continue;
      }
      keep_shard = true;
      auto view = shard.view(info.name);
      if (!view.ok() && view.status().code() == StatusCode::kFailedPrecondition) {
        const auto size = static_cast<size_t>(info.end - info.begin);
        IGNIS_ASSIGN_OR_RETURN(auto aligned, Buffer::allocate(CpuAllocator::global(), size));
        if (size) std::memcpy(aligned.data(), shard.data_base() + info.begin, size);
        view = aligned.view(info.dtype, info.shape);
        store->aligned_.push_back(std::move(aligned));
        IGNIS_LOG(kWarn, path.string(), ": copied misaligned tensor ", info.name);
      }
      if (!view.ok()) return view.status();
      store->views_.emplace(info.name, *view);
    }
    if (keep_shard) store->files_.push_back(std::move(shard));
  }
  if (index) {
    for (const auto& [name, path] : *index) {
      const auto it = actual.find(name);
      if (it == actual.end() || it->second != path) {
        return data_loss(str_cat(path.string(), ": index tensor missing from shard: ", name));
      }
    }
    for (const auto& [name, path] : actual) {
      const auto it = index->find(name);
      if (it == index->end() || it->second != path) {
        return data_loss(str_cat(path.string(), ": shard tensor missing from index: ", name));
      }
    }
  }
  return std::shared_ptr<const WeightStore>(std::move(store));
}

bool WeightStore::contains(std::string_view name) const noexcept { return views_.find(name) != views_.end(); }
Result<TensorView> WeightStore::get(std::string_view name) const {
  const auto it = views_.find(name);
  if (it == views_.end()) return not_found(str_cat("weight ", name));
  return it->second;
}
std::vector<std::string> WeightStore::names() const {
  std::vector<std::string> result;
  result.reserve(views_.size());
  for (const auto& entry : views_) result.push_back(entry.first);
  return result;
}
size_t WeightStore::num_aligned_copies() const noexcept { return aligned_.size(); }

}  // namespace ignis
