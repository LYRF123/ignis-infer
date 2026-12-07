#include "models/loader/mapped_file.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ignis::detail {
namespace {

constexpr int kRead = O_RDONLY | O_CLOEXEC | O_NONBLOCK;
constexpr int kDir = O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW;

struct ScopedFd {
  int fd;
  ~ScopedFd() { if (fd >= 0) ::close(fd); }
};

bool hex_id(const std::filesystem::path& component, size_t length) {
  const auto& value = component.native();
  return value.size() == length && std::all_of(value.begin(), value.end(), [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
  });
}

Result<int> open_beneath(int root_fd, const std::filesystem::path& relative,
                         const std::filesystem::path& path) {
  ScopedFd parent{-1};
  int base = root_fd;
  for (auto it = relative.begin(); it != relative.end();) {
    const auto part = *it++;
    const bool leaf = it == relative.end();
    const int fd = ::openat(base, part.c_str(), leaf ? kRead | O_NOFOLLOW : kDir);
    if (fd < 0) return io_error(str_cat(path.string(), ": ", std::strerror(errno)));
    if (leaf) return fd;
    if (parent.fd >= 0) ::close(parent.fd);
    base = parent.fd = fd;
  }
  return invalid_argument(str_cat(path.string(), ": empty shard target"));
}

Result<int> resolve_shard(int model_fd, const std::filesystem::path& path) {
  std::error_code ec;
  const auto model = std::filesystem::canonical(path.parent_path(), ec);
  if (ec) return io_error(str_cat(path.string(), ": ", ec.message()));
  const auto target = std::filesystem::canonical(path, ec);
  if (ec) return io_error(str_cat(path.string(), ": ", ec.message()));
  const auto local = target.lexically_relative(model);
  if (!local.empty() && *local.begin() != ".." && local != ".") {
    return open_beneath(model_fd, local, path);
  }

  const auto snapshots = model.parent_path();
  const auto repo = snapshots.parent_path();
  const auto blob = target.filename();
  if (snapshots.filename() != "snapshots" || !repo.filename().native().starts_with("models--") ||
      !hex_id(model.filename(), 40) || target.parent_path() != repo / "blobs" ||
      (!hex_id(blob, 40) && !hex_id(blob, 64))) {
    return invalid_argument(str_cat(path.string(), ": shard symlink escapes model directory"));
  }

  // Verify the snapshot and blobs directories through the original directory
  // descriptor. Reopen the canonical blob without following any further links.
  const ScopedFd snapshots_fd{::openat(model_fd, "..", kDir)};
  const ScopedFd repo_fd{::openat(snapshots_fd.fd, "..", kDir)};
  const ScopedFd verified_snapshots{::openat(repo_fd.fd, "snapshots", kDir)};
  const ScopedFd revision{::openat(verified_snapshots.fd, model.filename().c_str(), kDir)};
  const ScopedFd blobs{::openat(repo_fd.fd, "blobs", kDir)};
  struct stat from_model {}, from_snapshot {};
  if (blobs.fd < 0 || revision.fd < 0 || ::fstat(model_fd, &from_model) != 0 ||
      ::fstat(revision.fd, &from_snapshot) != 0 || from_model.st_dev != from_snapshot.st_dev ||
      from_model.st_ino != from_snapshot.st_ino) {
    return invalid_argument(str_cat(path.string(), ": invalid Hugging Face cache layout"));
  }
  return open_beneath(blobs.fd, blob, path);
}

}  // namespace

MappedFile::MappedFile(MappedFile&& other) noexcept { *this = std::move(other); }
MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
  if (this != &other) {
    reset();
    data_ = std::exchange(other.data_, nullptr);
    size_ = std::exchange(other.size_, 0);
  }
  return *this;
}
MappedFile::~MappedFile() { reset(); }
void MappedFile::reset() noexcept {
  if (data_) ::munmap(const_cast<std::byte*>(data_), size_);
  data_ = nullptr;
  size_ = 0;
}

Result<MappedFile> MappedFile::open(const std::filesystem::path& path) {
  return map_fd(::open(path.c_str(), kRead), path);
}

Result<MappedFile> MappedFile::open_shard(int model_fd, const std::filesystem::path& path) {
  const auto filename = path.filename();
  const int fd = ::openat(model_fd, filename.c_str(), kRead | O_NOFOLLOW);
  if (fd >= 0 || errno != ELOOP) return map_fd(fd, path);
  IGNIS_ASSIGN_OR_RETURN(auto resolved, resolve_shard(model_fd, path));
  return map_fd(resolved, path);
}

Result<MappedFile> MappedFile::map_fd(int fd, const std::filesystem::path& path) {
  if (fd < 0) {
    const int error = errno;
    if (error == ENOENT || error == ENOTDIR) return not_found(path.string());
    return io_error(str_cat(path.string(), ": ", std::strerror(error)));
  }
  struct stat info {};
  if (::fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) ||
      info.st_size < 0 || static_cast<uint64_t>(info.st_size) > SIZE_MAX) {
    ::close(fd);
    return io_error(str_cat(path.string(), ": invalid file size or type"));
  }
  MappedFile mapped;
  mapped.size_ = static_cast<size_t>(info.st_size);
  if (mapped.size_) {
    void* p = ::mmap(nullptr, mapped.size_, PROT_READ, MAP_PRIVATE, fd, 0);
    const int error = errno;
    ::close(fd);
    if (p == MAP_FAILED) return io_error(str_cat(path.string(), ": ", std::strerror(error)));
    mapped.data_ = static_cast<const std::byte*>(p);
  } else {
    ::close(fd);
  }
  return mapped;
}

}  // namespace ignis::detail
