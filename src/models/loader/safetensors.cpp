#include "ignis/models/safetensors.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <tuple>

#include "models/loader/json_util.h"
#include "models/loader/mapped_file.h"

namespace ignis {

static_assert(std::endian::native == std::endian::little);

struct SafetensorsFile::Impl {
  detail::MappedFile mapped;
  std::filesystem::path path;
  size_t data_start = 0;
  std::vector<TensorInfo> tensors;
  std::map<std::string, std::string> metadata;
};

SafetensorsFile::SafetensorsFile(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
SafetensorsFile::SafetensorsFile(SafetensorsFile&&) noexcept = default;
SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&&) noexcept = default;
SafetensorsFile::~SafetensorsFile() = default;

Result<SafetensorsFile> SafetensorsFile::open(const std::filesystem::path& path) {
  IGNIS_ASSIGN_OR_RETURN(auto mapped, detail::MappedFile::open(path));
  return parse(path, std::move(mapped));
}

Result<SafetensorsFile> SafetensorsFile::open_shard(int model_fd,
                                                   const std::filesystem::path& path) {
  IGNIS_ASSIGN_OR_RETURN(auto mapped, detail::MappedFile::open_shard(model_fd, path));
  return parse(path, std::move(mapped));
}

Result<SafetensorsFile> SafetensorsFile::parse(const std::filesystem::path& path,
                                              detail::MappedFile mapped) {
  auto impl = std::make_unique<Impl>();
  impl->mapped = std::move(mapped);
  impl->path = path;
  const auto bad = [&](std::string_view tensor, std::string_view message) {
    return data_loss(str_cat(path.string(), ": ", tensor, ": ", message));
  };
  if (impl->mapped.size() < 8) return bad("header", "truncated length");
  uint64_t length;
  std::memcpy(&length, impl->mapped.data(), sizeof(length));
  if (!length || length > 100'000'000 || length > impl->mapped.size() - 8) {
    return bad("header", "invalid length");
  }
  impl->data_start = static_cast<size_t>(8 + length);
  const auto* start = reinterpret_cast<const char*>(impl->mapped.data()) + 8;
  using nlohmann::json;
  try {
    bool duplicate = false;
    std::vector<std::map<std::string, bool, std::less<>>> object_keys;
    const auto on_parse = [&](int, json::parse_event_t event, json& value) {
      if (event == json::parse_event_t::object_start) object_keys.emplace_back();
      if (event == json::parse_event_t::object_end) object_keys.pop_back();
      if (event == json::parse_event_t::key &&
          !object_keys.back().emplace(value.get_ref<const std::string&>(), true).second) {
        duplicate = true;
      }
      return true;
    };
    const auto header = json::parse(start, start + length, on_parse, false);
    if (!header.is_object() || duplicate) return bad("header", "invalid JSON object");
    for (const auto& [name, entry] : header.items()) {
      if (name == "__metadata__") {
        if (!entry.is_object()) return bad(name, "expected object");
        for (const auto& [key, value] : entry.items()) {
          if (!value.is_string()) return bad(name, "expected string values");
          impl->metadata.emplace(key, value.get<std::string>());
        }
        continue;
      }
      if (!entry.is_object() || entry.size() != 3 || !entry.contains("dtype") ||
          !entry["dtype"].is_string() || !entry.contains("shape") || !entry["shape"].is_array() ||
          !entry.contains("data_offsets") || !entry["data_offsets"].is_array() ||
          entry["data_offsets"].size() != 2 || entry["shape"].size() > kMaxRank) {
        return bad(name, "invalid tensor entry");
      }
      auto dtype = dtype_from_name(entry["dtype"].get_ref<const std::string&>());
      if (!dtype.ok()) return dtype.status().with_context(str_cat(path.string(), ": ", name));
      std::array<int64_t, kMaxRank> dims{};
      size_t rank = 0;
      for (const auto& dim : entry["shape"]) {
        if (!dim.is_number_unsigned() || !detail::json_i64(dim, dims[rank++])) {
          return bad(name, "invalid dimension");
        }
      }
      const auto shape = Shape::from_dims({dims.data(), rank});
      if (!shape.ok()) return bad(name, "shape overflow");
      const auto& offsets = entry["data_offsets"];
      if (!offsets[0].is_number_unsigned() || !offsets[1].is_number_unsigned()) {
        return bad(name, "invalid offsets");
      }
      const auto begin = offsets[0].get<uint64_t>();
      const auto end = offsets[1].get<uint64_t>();
      uint64_t bytes;
      if (end < begin || end > impl->mapped.size() - impl->data_start ||
          __builtin_mul_overflow(static_cast<uint64_t>(shape->numel()), dtype_size(*dtype), &bytes) ||
          end - begin != bytes) {
        return bad(name, "tensor byte range mismatch");
      }
      if (*dtype == DType::kBool) {
        const auto* payload = impl->mapped.data() + impl->data_start;
        if (std::any_of(payload + begin, payload + end,
                        [](std::byte value) { return value > std::byte{1}; })) {
          return bad(name, "invalid BOOL payload byte");
        }
      }
      impl->tensors.push_back({name, *dtype, *shape, begin, end});
    }
    std::vector<const TensorInfo*> offsets;
    for (const auto& item : impl->tensors) offsets.push_back(&item);
    std::sort(offsets.begin(), offsets.end(), [](const auto* a, const auto* b) {
      return std::tie(a->begin, a->end) < std::tie(b->begin, b->end);
    });
    uint64_t cursor = 0;
    for (const auto* item : offsets) {
      if (item->begin != cursor) return bad(item->name, "overlap or hole in tensor data");
      cursor = item->end;
    }
    if (cursor != impl->mapped.size() - impl->data_start) return bad("data", "trailing bytes");
  } catch (const json::exception& e) {
    return bad("header", e.what());
  }
  return SafetensorsFile(std::move(impl));
}

const std::vector<TensorInfo>& SafetensorsFile::tensors() const noexcept { return impl_->tensors; }
const TensorInfo* SafetensorsFile::find(std::string_view name) const noexcept {
  const auto& items = tensors();
  const auto it = std::lower_bound(items.begin(), items.end(), name, [](const auto& item, auto key) {
    return item.name < key;
  });
  return it != items.end() && it->name == name ? &*it : nullptr;
}
const std::map<std::string, std::string>& SafetensorsFile::metadata() const noexcept {
  return impl_->metadata;
}
Result<TensorView> SafetensorsFile::view(std::string_view name) const {
  const auto* info = find(name);
  if (!info) return not_found(str_cat(path().string(), ": ", name));
  const auto* data = data_base() + info->begin;
  if (reinterpret_cast<uintptr_t>(data) % dtype_size(info->dtype)) {
    return failed_precondition(str_cat(path().string(), ": misaligned tensor ", name));
  }
  return TensorView::make(const_cast<std::byte*>(data), info->dtype, info->shape);
}
const std::byte* SafetensorsFile::data_base() const noexcept {
  return impl_->mapped.data() + impl_->data_start;
}
size_t SafetensorsFile::data_size() const noexcept { return impl_->mapped.size() - impl_->data_start; }
const std::filesystem::path& SafetensorsFile::path() const noexcept { return impl_->path; }

}  // namespace ignis
