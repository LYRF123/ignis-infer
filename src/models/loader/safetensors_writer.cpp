#include "ignis/models/safetensors.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>

#include "models/loader/json_util.h"

namespace ignis {
namespace {

bool write_bytes(int fd, const void* data, size_t bytes) {
  const auto* cursor = static_cast<const std::byte*>(data);
  while (bytes) {
    const auto count = ::write(fd, cursor, std::min(bytes, size_t{1} << 30));
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) return false;
    cursor += count;
    bytes -= static_cast<size_t>(count);
  }
  return true;
}

}  // namespace

Status SafetensorsWriter::add(std::string name, DType dtype, Shape shape,
                              std::span<const std::byte> bytes) {
  const auto item = dtype_size(dtype);
  size_t expected;
  if (!item || name == "__metadata__" || entries_.find(name) != entries_.end() ||
      __builtin_mul_overflow(static_cast<size_t>(shape.numel()), item, &expected) ||
      expected != bytes.size()) {
    return invalid_argument(str_cat("invalid or duplicate tensor ", name));
  }
  entries_.emplace(std::move(name), Entry{dtype, shape, {bytes.begin(), bytes.end()}});
  return {};
}

void SafetensorsWriter::set_metadata(std::string key, std::string value) {
  metadata_.insert_or_assign(std::move(key), std::move(value));
}

Status SafetensorsWriter::write(const std::filesystem::path& path) const {
  using nlohmann::json;
  std::vector<const std::pair<const std::string, Entry>*> ordered;
  for (const auto& entry : entries_) ordered.push_back(&entry);
  std::sort(ordered.begin(), ordered.end(), [](const auto* a, const auto* b) {
    const size_t a_size = dtype_size(a->second.dtype);
    const size_t b_size = dtype_size(b->second.dtype);
    return a_size == b_size ? a->first < b->first : a_size > b_size;
  });
  std::string header;
  try {
    json object = json::object();
    if (!metadata_.empty()) object["__metadata__"] = metadata_;
    uint64_t offset = 0;
    for (const auto* entry : ordered) {
      const auto& [name, tensor] = *entry;
      uint64_t end;
      if (__builtin_add_overflow(offset, tensor.bytes.size(), &end)) {
        return resource_exhausted("safetensors output size overflow");
      }
      object[name] = {{"dtype", dtype_name(tensor.dtype)},
                      {"shape", std::vector<int64_t>(tensor.shape.dims().begin(),
                                                     tensor.shape.dims().end())},
                      {"data_offsets", {offset, end}}};
      offset = end;
    }
    header = object.dump();
  } catch (const json::exception& e) {
    return invalid_argument(str_cat(path.string(), ": ", e.what()));
  }
  header.append((8 - header.size() % 8) % 8, ' ');
  if (header.size() > 100'000'000) return resource_exhausted("safetensors header exceeds 100 MB");
  const uint64_t length = header.size();
  auto temporary = path;
  temporary += ".tmp";
  const int fd = ::open(temporary.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
  if (fd < 0) return io_error(str_cat("cannot create ", temporary.string()));
  bool ok = write_bytes(fd, &length, sizeof(length)) && write_bytes(fd, header.data(), header.size());
  for (const auto* entry : ordered) {
    if (!ok) break;
    ok = write_bytes(fd, entry->second.bytes.data(), entry->second.bytes.size());
  }
  const int close_result = ::close(fd);
  if (!ok || close_result != 0 || ::rename(temporary.c_str(), path.c_str()) != 0) {
    ::unlink(temporary.c_str());
    return io_error(str_cat("cannot write ", path.string()));
  }
  return {};
}

}  // namespace ignis
