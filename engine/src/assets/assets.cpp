#include <filesystem>
#include <mosaic/assets/assets.hpp>
#include <mosaic/base/hash.hpp>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <mosaic_internal/bounded_json.hpp>
#include "assets_log.hpp"
#include "virtual_path_internal.hpp"
#include <mosaic/base/path_arg.hpp>

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace mosaic {

namespace {

[[nodiscard]] Result<std::string> NormalizeVirtualPath(std::string_view raw, bool allow_empty,
                                                       bool allow_trailing_slash) {
  mosaic::detail::VirtualPathOptions opts{};
  opts.allow_empty = allow_empty;
  opts.allow_trailing_slash = allow_trailing_slash;
  opts.single_trailing_slash_only = false;
  opts.error_category = ErrorCategory::InvalidArgument;
  opts.label = "virtual path";
  return mosaic::detail::NormalizeVirtualPath(raw, opts);
}

std::string Utf8(const std::filesystem::path &path) { return std::string(PathArg(path).Utf8()); }

/* Strict path-component prefix match (avoids string-prefix bugs like /tmp/pack
 * vs /tmp/pack_evil). */
[[nodiscard]] bool IsPathWithinRoot(const std::filesystem::path &canonical_root,
                                    const std::filesystem::path &candidate) {
  auto root_it = canonical_root.begin();
  auto cand_it = candidate.begin();
  for (; root_it != canonical_root.end(); ++root_it, ++cand_it) {
    if (cand_it == candidate.end() || *root_it != *cand_it) {
      return false;
    }
  }
  return true;
}

/* Verifies every intermediate component and the final
 * weakly_canonical path stay */
/* strictly within canonical_root, rejecting any escaping symlink with an
 * explicit security Error. */
[[nodiscard]] Result<std::filesystem::path>
ResolveContainedPath(std::string_view canonical_root_utf8, std::string_view normalized_rel_path) {
  const auto canonical_root = PathFromUtf8<std::filesystem::path>(canonical_root_utf8);
  std::filesystem::path cur = canonical_root;
  std::size_t pos = 0;

  while (pos <= normalized_rel_path.size()) {
    const std::size_t slash = normalized_rel_path.find('/', pos);
    const std::size_t end = (slash == std::string_view::npos) ? normalized_rel_path.size() : slash;
    const std::string_view seg = normalized_rel_path.substr(pos, end - pos);

    cur /= PathFromUtf8<std::filesystem::path>(seg);

    std::error_code ec;
    const auto sym_st = std::filesystem::symlink_status(cur, ec);
    if (!ec && std::filesystem::is_symlink(sym_st)) {
      const auto resolved_link = std::filesystem::weakly_canonical(cur, ec);
      if (ec || !IsPathWithinRoot(canonical_root, resolved_link)) {
        return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                     "Security violation: symlink escapes mount root for '" +
                                         std::string(normalized_rel_path) + "'"});
      }
    }

    if (slash == std::string_view::npos) {
      break;
    }
    pos = slash + 1;
  }

  std::error_code ec;
  const auto resolved = std::filesystem::weakly_canonical(cur, ec);
  if (ec) {
    return std::unexpected(
        Error{ErrorCategory::IoFailure,
              "Failed to canonicalize path '" + std::string(normalized_rel_path) + "'"});
  }
  if (!IsPathWithinRoot(canonical_root, resolved)) {
    return std::unexpected(
        Error{ErrorCategory::InvalidArgument, "Security violation: path escapes mount root for '" +
                                                  std::string(normalized_rel_path) + "'"});
  }

  return resolved;
}

#if !defined(_WIN32)

void ClosePosixFd(int fd) noexcept {
  if (fd < 0) {
    return;
  }
  int rc = 0;
  do {
    rc = ::close(fd);
  } while (rc < 0 && errno == EINTR);
}

struct ScopedPosixFd {
  int fd = -1;
  ~ScopedPosixFd() { ClosePosixFd(fd); }
  int Release() noexcept { return std::exchange(fd, -1); }
};

struct OpenedContainedFile {
  int fd = -1;
  u64 size = 0;
};

/* Walks canonical_root component-by-component with openat(O_NOFOLLOW|O_CLOEXEC)
   and validates S_ISREG via fstat on the opened descriptor, eliminating
   symlink and FIFO TOCTOU races. Returns fd == -1 when the path does not exist
   or is not a regular file. */
[[nodiscard]] Result<OpenedContainedFile>
OpenContainedRegularFilePosix(std::string_view canonical_root_utf8,
                              std::string_view normalized_rel_path) {
  const std::string root_str(canonical_root_utf8);
  int dir_fd = -1;
  do {
    dir_fd = ::open(root_str.c_str(), O_RDONLY | O_DIRECTORY
#ifdef O_CLOEXEC
                                          | O_CLOEXEC
#endif
    );
  } while (dir_fd < 0 && errno == EINTR);
  if (dir_fd < 0) {
    if (errno == ENOENT || errno == ENOTDIR) {
      return OpenedContainedFile{};
    }
    return std::unexpected(
        Error{ErrorCategory::IoFailure, "Failed to open mount root '" + root_str + "'"});
  }
  ScopedPosixFd cur_dir{dir_fd};

  std::size_t pos = 0;
  while (pos <= normalized_rel_path.size()) {
    const std::size_t slash = normalized_rel_path.find('/', pos);
    const bool is_last = (slash == std::string_view::npos);
    const std::size_t end = is_last ? normalized_rel_path.size() : slash;
    const std::string seg(normalized_rel_path.substr(pos, end - pos));
    if (seg.empty() || seg == "." || seg == "..") {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument,
                "Invalid path segment in '" + std::string(normalized_rel_path) + "'"});
    }

    int flags = O_RDONLY | O_NOFOLLOW;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    flags |= is_last ? O_NONBLOCK : O_DIRECTORY;

    int next_fd = -1;
    do {
      next_fd = ::openat(cur_dir.fd, seg.c_str(), flags);
    } while (next_fd < 0 && errno == EINTR);

    if (next_fd < 0) {
      const int err = errno;
      if (err == ENOENT || err == ENOTDIR) {
        return OpenedContainedFile{};
      }
      if (err == ELOOP) {
        return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                     "Security violation: symlink traversal disallowed for '" +
                                         std::string(normalized_rel_path) + "'"});
      }
      if (err == EISDIR && is_last) {
        return OpenedContainedFile{};
      }
      return std::unexpected(
          Error{ErrorCategory::IoFailure,
                "Failed to open asset '" + std::string(normalized_rel_path) + "'"});
    }

    if (is_last) {
      ScopedPosixFd file_guard{next_fd};
      struct stat st {};
      if (::fstat(file_guard.fd, &st) != 0) {
        return std::unexpected(
            Error{ErrorCategory::IoFailure,
                  "Failed to stat asset '" + std::string(normalized_rel_path) + "'"});
      }
      if (!S_ISREG(st.st_mode)) {
        return OpenedContainedFile{};
      }
      if (st.st_size < 0) {
        return std::unexpected(
            Error{ErrorCategory::IoFailure,
                  "Invalid negative file size for '" + std::string(normalized_rel_path) + "'"});
      }
      return OpenedContainedFile{file_guard.Release(), static_cast<u64>(st.st_size)};
    }

    ClosePosixFd(cur_dir.fd);
    cur_dir.fd = next_fd;
    pos = slash + 1;
  }

  return OpenedContainedFile{};
}

[[nodiscard]] Result<std::vector<u8>> ReadPosixFdAll(int fd, u64 size, std::string_view label) {
  if (size > static_cast<u64>(std::numeric_limits<std::size_t>::max())) {
    return std::unexpected(
        Error{ErrorCategory::IoFailure,
              "Asset file size exceeds addressable memory: '" + std::string(label) + "'"});
  }
  std::vector<u8> data(static_cast<std::size_t>(size));
  std::size_t offset = 0u;
  while (offset < data.size()) {
    const ssize_t n =
        ::pread(fd, data.data() + offset, data.size() - offset, static_cast<off_t>(offset));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return std::unexpected(
          Error{ErrorCategory::IoFailure, "Failed to read file: '" + std::string(label) + "'"});
    }
    if (n == 0) {
      return std::unexpected(
          Error{ErrorCategory::IoFailure, "Short read from file: '" + std::string(label) + "'"});
    }
    offset += static_cast<std::size_t>(n);
  }
  return data;
}

#else

[[nodiscard]] Result<std::vector<u8>> ReadFileBytes(const std::filesystem::path &file_path) {
  std::ifstream ifs(file_path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    return std::unexpected(
        Error{ErrorCategory::IoFailure, "Failed to open file: '" + Utf8(file_path) + "'"});
  }

  const std::streampos end_pos = ifs.tellg();
  if (end_pos < 0) {
    return std::unexpected(
        Error{ErrorCategory::IoFailure, "Failed to query file size: '" + Utf8(file_path) + "'"});
  }

  const std::size_t size = static_cast<std::size_t>(end_pos);
  std::vector<u8> data(size);
  if (size > 0) {
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(size));
    if (!ifs.good()) {
      return std::unexpected(
          Error{ErrorCategory::IoFailure, "Failed to read file: '" + Utf8(file_path) + "'"});
    }
  }
  return data;
}

#endif

[[nodiscard]] Result<std::optional<std::vector<u8>>>
ReadContainedDirectoryFile(std::string_view canonical_root_utf8,
                           std::string_view normalized_rel_path) {
#if !defined(_WIN32)
  MOSAIC_TRY_ASSIGN(const OpenedContainedFile opened,
                    OpenContainedRegularFilePosix(canonical_root_utf8, normalized_rel_path));
  if (opened.fd < 0) {
    return std::optional<std::vector<u8>>{std::nullopt};
  }
  ScopedPosixFd guard{opened.fd};
  MOSAIC_TRY_ASSIGN(std::vector<u8> data,
                    ReadPosixFdAll(guard.fd, opened.size, normalized_rel_path));
  return std::optional<std::vector<u8>>{std::move(data)};
#else
  MOSAIC_TRY_ASSIGN(const std::filesystem::path resolved,
                    ResolveContainedPath(canonical_root_utf8, normalized_rel_path));
  std::error_code ec;
  if (!std::filesystem::is_regular_file(resolved, ec)) {
    return std::optional<std::vector<u8>>{std::nullopt};
  }
  MOSAIC_TRY_ASSIGN(std::vector<u8> data, ReadFileBytes(resolved));
  return std::optional<std::vector<u8>>{std::move(data)};
#endif
}

[[nodiscard]] std::optional<std::string_view> StripMountPrefix(std::string_view mount_prefix,
                                                               std::string_view virtual_path) {
  if (mount_prefix.empty()) {
    return virtual_path;
  }
  if (virtual_path.size() > mount_prefix.size() && virtual_path.starts_with(mount_prefix) &&
      virtual_path[mount_prefix.size()] == '/') {
    return virtual_path.substr(mount_prefix.size() + 1);
  }
  return std::nullopt;
}

[[nodiscard]] bool MatchesPrefix(std::string_view prefix, std::string_view virtual_path) {
  if (prefix.empty()) {
    return true;
  }
  if (virtual_path == prefix) {
    return true;
  }
  return virtual_path.size() > prefix.size() && virtual_path.starts_with(prefix) &&
         virtual_path[prefix.size()] == '/';
}

[[nodiscard]] bool IsArrayPatchObject(const nlohmann::json &obj) {
  return obj.is_object() &&
         (obj.contains("$append") || obj.contains("$prepend") || obj.contains("$remove"));
}

constexpr std::size_t kMaxPatchedJsonBytes = 128u * 1024u * 1024u;
constexpr std::size_t kJsonNodeByteOverhead = 32u;

struct JsonBudget {
  std::size_t remaining_nodes = 1'000'000u;
  std::size_t remaining_bytes = kMaxPatchedJsonBytes;
};

[[nodiscard]] bool ChargeJsonBytes(const nlohmann::json &node,
                                   std::size_t &remaining_bytes) noexcept {
  auto take = [&](std::size_t n) noexcept -> bool {
    if (n > remaining_bytes) {
      return false;
    }
    remaining_bytes -= n;
    return true;
  };
  if (!take(kJsonNodeByteOverhead)) {
    return false;
  }
  if (node.is_string()) {
    return take(node.get_ref<const std::string &>().size());
  }
  if (node.is_object()) {
    for (const auto &[k, v] : node.items()) {
      if (!take(k.size() + kJsonNodeByteOverhead) || !ChargeJsonBytes(v, remaining_bytes)) {
        return false;
      }
    }
  } else if (node.is_array()) {
    for (const auto &el : node) {
      if (!ChargeJsonBytes(el, remaining_bytes)) {
        return false;
      }
    }
  }
  return true;
}

[[nodiscard]] bool ChargeJsonNodes(const nlohmann::json &node, JsonBudget &budget) noexcept {
  if (budget.remaining_nodes == 0u || kJsonNodeByteOverhead > budget.remaining_bytes) {
    return false;
  }
  --budget.remaining_nodes;
  budget.remaining_bytes -= kJsonNodeByteOverhead;
  if (node.is_string()) {
    const std::size_t len = node.get_ref<const std::string &>().size();
    if (len > budget.remaining_bytes) {
      return false;
    }
    budget.remaining_bytes -= len;
  } else if (node.is_object()) {
    for (const auto &[k, v] : node.items()) {
      const std::size_t key_cost = k.size() + kJsonNodeByteOverhead;
      if (key_cost > budget.remaining_bytes) {
        return false;
      }
      budget.remaining_bytes -= key_cost;
      if (!ChargeJsonNodes(v, budget)) {
        return false;
      }
    }
  } else if (node.is_array()) {
    for (const auto &el : node) {
      if (!ChargeJsonNodes(el, budget)) {
        return false;
      }
    }
  }
  return true;
}

[[nodiscard]] VoidResult CheckJsonDepth(const nlohmann::json &node, u32 depth, u32 max_depth) {
  if (depth > max_depth) {
    return std::unexpected(
        Error{ErrorCategory::InvalidArgument,
              "JSON document exceeds maximum nesting depth of " + std::to_string(max_depth)});
  }
  if (node.is_object()) {
    for (const auto &[key, val] : node.items()) {
      (void)key;
      VoidResult r = CheckJsonDepth(val, depth + 1, max_depth);
      if (!r)
        return r;
    }
  } else if (node.is_array()) {
    for (const auto &el : node) {
      VoidResult r = CheckJsonDepth(el, depth + 1, max_depth);
      if (!r)
        return r;
    }
  }
  return {};
}

[[nodiscard]] VoidResult ApplyMergePatch(nlohmann::json &target, const nlohmann::json &patch,
                                         u32 depth, u32 max_depth, JsonBudget &budget) {
  if (depth > max_depth) {
    return std::unexpected(
        Error{ErrorCategory::InvalidArgument,
              "JSON merge patch exceeds maximum depth of " + std::to_string(max_depth)});
  }

  if (!patch.is_object()) {
    if (!ChargeJsonNodes(patch, budget)) {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument, "JSON patch expansion budget exceeded"});
    }
    target = patch;
    return {};
  }

  if (IsArrayPatchObject(patch)) {
    for (const auto &[key, val] : patch.items()) {
      (void)val;
      if (key != "$append" && key != "$prepend" && key != "$remove") {
        return std::unexpected(
            Error{ErrorCategory::ParseFailure, "Array patch object contains unrecognized key '" +
                                                   key + "' alongside array directives"});
      }
    }

    if (target.is_null()) {
      target = nlohmann::json::array();
    } else if (!target.is_array()) {
      return std::unexpected(Error{ErrorCategory::ParseFailure,
                                   "Cannot apply array patch directives ($append/$prepend/$remove) "
                                   "to non-array target"});
    }

    if (patch.contains("$remove")) {
      const auto &rem = patch["$remove"];
      if (!rem.is_array()) {
        return std::unexpected(
            Error{ErrorCategory::ParseFailure, "'$remove' directive must be a JSON array"});
      }
      for (const auto &item : rem) {
        auto it = std::remove(target.begin(), target.end(), item);
        target.erase(it, target.end());
      }
    }

    if (patch.contains("$prepend")) {
      const auto &pre = patch["$prepend"];
      if (!pre.is_array()) {
        return std::unexpected(
            Error{ErrorCategory::ParseFailure, "'$prepend' directive must be a JSON array"});
      }
      nlohmann::json next = nlohmann::json::array();
      for (const auto &item : pre) {
        if (!ChargeJsonNodes(item, budget)) {
          return std::unexpected(
              Error{ErrorCategory::InvalidArgument, "JSON patch expansion budget exceeded"});
        }
        next.push_back(item);
      }
      for (auto &item : target) {
        next.push_back(std::move(item));
      }
      target = std::move(next);
    }

    if (patch.contains("$append")) {
      const auto &app = patch["$append"];
      if (!app.is_array()) {
        return std::unexpected(
            Error{ErrorCategory::ParseFailure, "'$append' directive must be a JSON array"});
      }
      for (const auto &item : app) {
        if (!ChargeJsonNodes(item, budget)) {
          return std::unexpected(
              Error{ErrorCategory::InvalidArgument, "JSON patch expansion budget exceeded"});
        }
        target.push_back(item);
      }
    }

    return {};
  }

  if (!target.is_object()) {
    target = nlohmann::json::object();
  }

  for (const auto &[key, val] : patch.items()) {
    if (val.is_null()) {
      target.erase(key);
    } else if (target.contains(key)) {
      VoidResult r = ApplyMergePatch(target[key], val, depth + 1, max_depth, budget);
      if (!r)
        return r;
    } else if (val.is_object()) {
      const std::size_t key_cost = key.size() + kJsonNodeByteOverhead;
      if (budget.remaining_nodes == 0u || key_cost > budget.remaining_bytes) {
        return std::unexpected(
            Error{ErrorCategory::InvalidArgument, "JSON patch expansion budget exceeded"});
      }
      --budget.remaining_nodes;
      budget.remaining_bytes -= key_cost;
      target[key] = IsArrayPatchObject(val) ? nlohmann::json::array() : nlohmann::json::object();
      VoidResult r = ApplyMergePatch(target[key], val, depth + 1, max_depth, budget);
      if (!r)
        return r;
    } else {
      const std::size_t key_cost = key.size() + kJsonNodeByteOverhead;
      if (key_cost > budget.remaining_bytes) {
        return std::unexpected(
            Error{ErrorCategory::InvalidArgument, "JSON patch expansion budget exceeded"});
      }
      budget.remaining_bytes -= key_cost;
      if (!ChargeJsonNodes(val, budget)) {
        return std::unexpected(
            Error{ErrorCategory::InvalidArgument, "JSON patch expansion budget exceeded"});
      }
      target[key] = val;
    }
  }

  return {};
}

} /* namespace */

struct StagedPackMount {
  PackManifest manifest;
  std::string normalized_prefix;
  std::string canonical_root;
  std::shared_ptr<const ZipPack> zip;
};

[[nodiscard]] Result<StagedPackMount> StagePackFromPath(std::string_view dir_or_zip_sv,
                                                        ZipLimits limits) {
  const auto dir_or_zip = PathFromUtf8<std::filesystem::path>(dir_or_zip_sv);
  std::error_code ec;
  const auto status = std::filesystem::status(dir_or_zip, ec);
  if (ec || !std::filesystem::exists(status)) {
    return std::unexpected(Error{ErrorCategory::FileNotFound,
                                 "Pack path not found: '" + std::string(dir_or_zip_sv) + "'"});
  }

  if (std::filesystem::is_directory(status)) {
    const auto canonical_root = std::filesystem::canonical(dir_or_zip, ec);
    if (ec) {
      return std::unexpected(
          Error{ErrorCategory::IoFailure,
                "Failed to canonicalize pack directory: '" + std::string(dir_or_zip_sv) + "'"});
    }

    auto maybe_bytes = ReadContainedDirectoryFile(Utf8(canonical_root), "pack.json");
    if (!maybe_bytes) {
      return std::unexpected(std::move(maybe_bytes.error()));
    }
    if (!maybe_bytes->has_value()) {
      return std::unexpected(
          Error{ErrorCategory::FileNotFound,
                "Pack directory is missing pack.json: '" + std::string(dir_or_zip_sv) + "'"});
    }
    const std::vector<u8> &bytes = **maybe_bytes;
    const std::string_view json_text(reinterpret_cast<const char *>(bytes.data()), bytes.size());
    auto manifest = ParsePackManifest(json_text);
    if (!manifest) {
      return std::unexpected(std::move(manifest.error()));
    }

    auto norm_prefix = NormalizeVirtualPath(manifest->mount_prefix, /*allow_empty=*/true,
                                            /*allow_trailing_slash=*/true);
    if (!norm_prefix) {
      return std::unexpected(std::move(norm_prefix.error()));
    }

    return StagedPackMount{
        .manifest = std::move(*manifest),
        .normalized_prefix = std::move(*norm_prefix),
        .canonical_root = Utf8(canonical_root),
        .zip = nullptr,
    };
  }

  if (std::filesystem::is_regular_file(status)) {
    auto zip = ZipPack::Open(dir_or_zip_sv, limits);
    if (!zip) {
      return std::unexpected(std::move(zip.error()));
    }
    auto bytes = zip->ReadEntry("pack.json");
    if (!bytes) {
      return std::unexpected(std::move(bytes.error()));
    }
    const std::string_view json_text(reinterpret_cast<const char *>(bytes->data()), bytes->size());
    auto manifest = ParsePackManifest(json_text);
    if (!manifest) {
      return std::unexpected(std::move(manifest.error()));
    }

    auto norm_prefix = NormalizeVirtualPath(manifest->mount_prefix, /*allow_empty=*/true,
                                            /*allow_trailing_slash=*/true);
    if (!norm_prefix) {
      return std::unexpected(std::move(norm_prefix.error()));
    }

    return StagedPackMount{
        .manifest = std::move(*manifest),
        .normalized_prefix = std::move(*norm_prefix),
        .canonical_root = {},
        .zip = std::make_shared<ZipPack>(std::move(*zip)),
    };
  }

  return std::unexpected(
      Error{ErrorCategory::InvalidArgument,
            "Pack path must be a directory or .zip file: '" + std::string(dir_or_zip_sv) + "'"});
}

[[nodiscard]] bool IsPackCandidate(const std::filesystem::path &candidate) {
  std::error_code ec;
  if (candidate.empty()) {
    return false;
  }
  const auto st = std::filesystem::status(candidate, ec);
  if (ec || !std::filesystem::exists(st)) {
    return false;
  }
  if (std::filesystem::is_directory(st)) {
    return std::filesystem::is_regular_file(candidate / "pack.json", ec) && !ec;
  }
  return std::filesystem::is_regular_file(st);
}

Assets::Assets(Assets &&other) noexcept {
  std::unique_lock<std::shared_mutex> lock(other.mutex_);
  mounts_ = std::move(other.mounts_);
  next_mount_seq_ = other.next_mount_seq_;
  other.next_mount_seq_ = 0;
}

Assets &Assets::operator=(Assets &&other) noexcept {
  if (this != &other) {
    std::scoped_lock lock(mutex_, other.mutex_);
    mounts_ = std::move(other.mounts_);
    next_mount_seq_ = other.next_mount_seq_;
    other.next_mount_seq_ = 0;
  }
  return *this;
}

bool Assets::HasPackIdLocked(std::string_view pack_id) const noexcept {
  for (const Mount &m : mounts_) {
    if (m.pack_id == pack_id) {
      return true;
    }
  }
  return false;
}

void Assets::InsertMountSortedLocked(Mount mount) {
  auto cmp = [](const Mount &a, const Mount &b) noexcept {
    if (a.priority != b.priority) {
      return a.priority > b.priority;
    }
    return a.mount_seq > b.mount_seq;
  };
  const auto pos = std::upper_bound(mounts_.begin(), mounts_.end(), mount, cmp);
  mounts_.insert(pos, std::move(mount));
}

VoidResult Assets::InsertMountCheckedLocked(Mount mount) {
  if (HasPackIdLocked(mount.pack_id)) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                 "Duplicate pack id already mounted: '" + mount.pack_id + "'"});
  }
  mount.mount_seq = next_mount_seq_++;
  InsertMountSortedLocked(std::move(mount));
  return {};
}

[[nodiscard]] Result<std::string> ValidateMountArgs(std::string_view pack_id,
                                                    std::string_view mount_prefix) {
  if (pack_id.empty()) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument, "Pack id must not be empty"});
  }
  return NormalizeVirtualPath(mount_prefix, /*allow_empty=*/true,
                              /*allow_trailing_slash=*/true);
}

VoidResult Assets::MountDirectory(std::string pack_id, std::string_view root_dir_sv, i32 priority,
                                  std::string mount_prefix) {
  const auto root_dir = PathFromUtf8<std::filesystem::path>(root_dir_sv);
  MOSAIC_TRY_ASSIGN(auto norm_prefix, ValidateMountArgs(pack_id, mount_prefix));

  std::error_code ec;
  const auto status = std::filesystem::status(root_dir, ec);
  if (ec || !std::filesystem::exists(status)) {
    return std::unexpected(Error{ErrorCategory::FileNotFound, "Mount directory does not exist: '" +
                                                                  std::string(root_dir_sv) + "'"});
  }
  if (!std::filesystem::is_directory(status)) {
    return std::unexpected(
        Error{ErrorCategory::InvalidArgument,
              "Mount path is not a directory: '" + std::string(root_dir_sv) + "'"});
  }

  const auto canonical_root = std::filesystem::canonical(root_dir, ec);
  if (ec) {
    return std::unexpected(
        Error{ErrorCategory::IoFailure,
              "Failed to canonicalize mount directory: '" + std::string(root_dir_sv) + "'"});
  }

  std::unique_lock<std::shared_mutex> lock(mutex_);
  return InsertMountCheckedLocked(Mount{
      .pack_id = std::move(pack_id),
      .priority = priority,
      .mount_seq = 0,
      .mount_prefix = std::move(norm_prefix),
      .canonical_root = Utf8(canonical_root),
      .zip = nullptr,
  });
}

VoidResult Assets::MountZip(std::string pack_id, std::string_view zip_path, i32 priority,
                            std::string mount_prefix, ZipLimits limits) {
  MOSAIC_TRY_ASSIGN(auto norm_prefix, ValidateMountArgs(pack_id, mount_prefix));
  MOSAIC_TRY_ASSIGN(auto zip, ZipPack::Open(zip_path, limits));
  std::unique_lock<std::shared_mutex> lock(mutex_);
  return InsertMountCheckedLocked(Mount{
      .pack_id = std::move(pack_id),
      .priority = priority,
      .mount_seq = 0,
      .mount_prefix = std::move(norm_prefix),
      .canonical_root = {},
      .zip = std::make_shared<ZipPack>(std::move(zip)),
  });
}

VoidResult Assets::MountZipMemory(std::string pack_id, std::span<const u8> bytes, i32 priority,
                                  std::string mount_prefix, ZipLimits limits) {
  MOSAIC_TRY_ASSIGN(auto norm_prefix, ValidateMountArgs(pack_id, mount_prefix));
  MOSAIC_TRY_ASSIGN(auto zip, ZipPack::OpenMemory(bytes, limits));
  std::unique_lock<std::shared_mutex> lock(mutex_);
  return InsertMountCheckedLocked(Mount{
      .pack_id = std::move(pack_id),
      .priority = priority,
      .mount_seq = 0,
      .mount_prefix = std::move(norm_prefix),
      .canonical_root = {},
      .zip = std::make_shared<ZipPack>(std::move(zip)),
  });
}

Result<PackManifest> Assets::MountPack(std::string_view dir_or_zip_sv, SemVer host_api,
                                       ZipLimits limits) {
  auto staged = StagePackFromPath(dir_or_zip_sv, limits);
  if (!staged) {
    return std::unexpected(std::move(staged.error()));
  }
  if (!staged->manifest.host_api.Contains(host_api)) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                 "Pack '" + staged->manifest.id + "' requires host API in range " +
                                     ToString(staged->manifest.host_api) + ", but host API is " +
                                     ToString(host_api)});
  }

  PackManifest out_manifest = staged->manifest;
  std::unique_lock<std::shared_mutex> lock(mutex_);
  VoidResult mounted = InsertMountCheckedLocked(Mount{
      .pack_id = std::move(staged->manifest.id),
      .priority = staged->manifest.load_order,
      .mount_seq = 0,
      .mount_prefix = std::move(staged->normalized_prefix),
      .canonical_root = std::move(staged->canonical_root),
      .zip = std::move(staged->zip),
  });
  if (!mounted) {
    return std::unexpected(std::move(mounted.error()));
  }
  LOG_INFO(logcat::LogPacks, "Mounted pack '{}' v{} from '{}' (load order {})", out_manifest.id,
           ToString(out_manifest.version), dir_or_zip_sv, out_manifest.load_order);
  return out_manifest;
}

Result<std::vector<PackManifest>> Assets::MountPackSet(std::span<const std::string_view> pack_paths,
                                                       SemVer host_api, ZipLimits limits) {
  if (pack_paths.empty()) {
    return std::vector<PackManifest>{};
  }

  std::vector<StagedPackMount> staged;
  staged.reserve(pack_paths.size());
  std::vector<PackManifest> manifests;
  manifests.reserve(pack_paths.size());

  for (const std::string_view path : pack_paths) {
    auto s = StagePackFromPath(path, limits);
    if (!s) {
      return std::unexpected(std::move(s.error()));
    }
    manifests.push_back(s->manifest);
    staged.push_back(std::move(*s));
  }

  auto order = ResolvePackOrder(manifests, host_api);
  if (!order) {
    return std::unexpected(std::move(order.error()));
  }

  std::vector<std::size_t> ordered_indices;
  ordered_indices.reserve(order->size());
  const PackManifest *base_ptr = manifests.data();
  for (const PackManifest *mp : *order) {
    ordered_indices.push_back(static_cast<std::size_t>(mp - base_ptr));
  }

  std::vector<PackManifest> result;
  result.reserve(ordered_indices.size());

  std::unique_lock<std::shared_mutex> lock(mutex_);
  for (const std::size_t idx : ordered_indices) {
    if (HasPackIdLocked(staged[idx].manifest.id)) {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument,
                "Duplicate pack id already mounted: '" + staged[idx].manifest.id + "'"});
    }
  }

  /* A pack never ranks below one ordered before it, so a dependent overrides its
     dependencies even when its own load_order is lower. */
  i32 priority = std::numeric_limits<i32>::min();
  for (const std::size_t idx : ordered_indices) {
    result.push_back(staged[idx].manifest);
    priority = std::max(priority, staged[idx].manifest.load_order);
    Mount m{
        .pack_id = std::move(staged[idx].manifest.id),
        .priority = priority,
        .mount_seq = next_mount_seq_++,
        .mount_prefix = std::move(staged[idx].normalized_prefix),
        .canonical_root = std::move(staged[idx].canonical_root),
        .zip = std::move(staged[idx].zip),
    };
    InsertMountSortedLocked(std::move(m));
  }

  return result;
}

Result<PackManifest> Assets::MountEngineDefaults(std::string_view argv0, SemVer host_api,
                                                 ZipLimits limits) {
  std::vector<std::filesystem::path> candidates;
  candidates.emplace_back(std::filesystem::path("content") / "engine");
  candidates.emplace_back(std::filesystem::path("content") / "engine.zip");

  if (!argv0.empty()) {
    std::error_code ec;
    const std::filesystem::path exe_path =
        std::filesystem::absolute(std::filesystem::path(argv0), ec);
    if (!ec && exe_path.has_parent_path()) {
      const std::filesystem::path exe_dir = exe_path.parent_path();
      candidates.emplace_back(exe_dir / "content" / "engine");
      candidates.emplace_back(exe_dir / "content" / "engine.zip");
      candidates.emplace_back(exe_dir.parent_path() / "content" / "engine");
      candidates.emplace_back(exe_dir.parent_path() / "content" / "engine.zip");
    }
  }

  candidates.emplace_back(std::filesystem::path("bin") / "content" / "engine");
  candidates.emplace_back(std::filesystem::path("bin") / "content" / "engine.zip");
  candidates.emplace_back(std::filesystem::path("engine") / "assets");

  for (const std::filesystem::path &cand : candidates) {
    if (IsPackCandidate(cand)) {
      return MountPack(Utf8(cand), host_api, limits);
    }
  }

  return std::unexpected(Error{ErrorCategory::FileNotFound,
                               "Failed to locate default engine Pack #0 (checked content/engine, "
                               "<exe_dir>/content/engine, bin/content/engine, and engine/assets)"});
}

size_t Assets::Unmount(std::string_view pack_id) {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  return std::erase_if(mounts_, [&](const Mount &mount) { return mount.pack_id == pack_id; });
}

void Assets::ClearMounts() {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  mounts_.clear();
  next_mount_seq_ = 0;
}

Result<bool> Assets::Exists(std::string_view virtual_path) const {
  auto norm = NormalizeVirtualPath(virtual_path, /*allow_empty=*/false,
                                   /*allow_trailing_slash=*/false);
  if (!norm) {
    return std::unexpected(std::move(norm.error()));
  }

  std::shared_lock<std::shared_mutex> lock(mutex_);
  for (const Mount &m : mounts_) {
    const auto rel = StripMountPrefix(m.mount_prefix, *norm);
    if (!rel)
      continue;

    if (m.zip != nullptr) {
      if (m.zip->Contains(*rel)) {
        return true;
      }
    } else {
      auto resolved = ResolveContainedPath(m.canonical_root, *rel);
      if (!resolved) {
        return std::unexpected(std::move(resolved.error()));
      }
      std::error_code ec;
      if (std::filesystem::is_regular_file(*resolved, ec)) {
        return true;
      }
    }
  }

  return false;
}

Result<std::vector<u8>> Assets::ReadBytes(std::string_view virtual_path,
                                          AssetAttribution *out_attr) const {
  auto norm = NormalizeVirtualPath(virtual_path, /*allow_empty=*/false,
                                   /*allow_trailing_slash=*/false);
  if (!norm) {
    return std::unexpected(std::move(norm.error()));
  }

  struct MountSnapshot {
    std::string pack_id;
    std::string rel_path;
    std::string canonical_root;
    std::shared_ptr<const ZipPack> zip;
  };
  std::vector<MountSnapshot> candidates;
  {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    candidates.reserve(mounts_.size());
    for (const Mount &m : mounts_) {
      const auto rel = StripMountPrefix(m.mount_prefix, *norm);
      if (!rel)
        continue;
      if (m.zip != nullptr && !m.zip->Contains(*rel))
        continue;
      candidates.push_back(MountSnapshot{
          .pack_id = m.pack_id,
          .rel_path = std::string(*rel),
          .canonical_root = (m.zip != nullptr) ? std::string{} : m.canonical_root,
          .zip = m.zip,
      });
    }
  }

  for (const MountSnapshot &c : candidates) {
    if (c.zip != nullptr) {
      auto data = c.zip->ReadEntry(c.rel_path);
      if (!data)
        return std::unexpected(std::move(data.error()));
      if (out_attr != nullptr) {
        out_attr->pack_id = c.pack_id;
        out_attr->virtual_path = *norm;
      }
      return data;
    }

    auto maybe_data = ReadContainedDirectoryFile(c.canonical_root, c.rel_path);
    if (!maybe_data)
      return std::unexpected(std::move(maybe_data.error()));
    if (!maybe_data->has_value())
      continue;
    if (out_attr != nullptr) {
      out_attr->pack_id = c.pack_id;
      out_attr->virtual_path = *norm;
    }
    return std::move(**maybe_data);
  }

  return std::unexpected(Error{ErrorCategory::FileNotFound, "Asset not found: '" + *norm + "'"});
}

AssetReader::AssetReader() = default;

AssetReader::AssetReader(AssetReader &&other) noexcept
    : size_(std::exchange(other.size_, 0)),
      zip_entry_offset_(std::exchange(other.zip_entry_offset_, 0)),
      zip_streamed_(std::exchange(other.zip_streamed_, false)),
      native_fd_(std::exchange(other.native_fd_, -1)), file_(std::move(other.file_)),
      zip_(std::move(other.zip_)), view_(std::exchange(other.view_, std::span<const u8>{})),
      owned_(std::move(other.owned_)) {}

AssetReader &AssetReader::operator=(AssetReader &&other) noexcept {
  if (this != &other) {
#if !defined(_WIN32)
    if (native_fd_ >= 0) {
      ClosePosixFd(static_cast<int>(native_fd_));
    }
#endif
    size_ = std::exchange(other.size_, 0);
    zip_entry_offset_ = std::exchange(other.zip_entry_offset_, 0);
    zip_streamed_ = std::exchange(other.zip_streamed_, false);
    native_fd_ = std::exchange(other.native_fd_, -1);
    file_ = std::move(other.file_);
    zip_ = std::move(other.zip_);
    view_ = std::exchange(other.view_, std::span<const u8>{});
    owned_ = std::move(other.owned_);
  }
  return *this;
}

AssetReader::~AssetReader() {
#if !defined(_WIN32)
  if (native_fd_ >= 0) {
    ClosePosixFd(static_cast<int>(native_fd_));
    native_fd_ = -1;
  }
#endif
}

Result<std::size_t> AssetReader::ReadAt(u64 offset, std::span<u8> dst) {
  if (offset >= size_ || dst.empty())
    return std::size_t{0};
  const auto count = static_cast<std::size_t>(std::min<u64>(dst.size(), size_ - offset));
#if !defined(_WIN32)
  if (native_fd_ >= 0) {
    std::size_t done = 0u;
    while (done < count) {
      const ssize_t n = ::pread(static_cast<int>(native_fd_), dst.data() + done, count - done,
                                static_cast<off_t>(offset + done));
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        return std::unexpected(Error{ErrorCategory::IoFailure, "Failed reading asset file"});
      }
      if (n == 0) {
        return std::unexpected(Error{ErrorCategory::IoFailure, "Short read from asset file"});
      }
      done += static_cast<std::size_t>(n);
    }
    return count;
  }
#endif
  if (zip_streamed_ && zip_) {
    MOSAIC_TRY(zip_->ReadRawRange(zip_entry_offset_ + offset, dst.subspan(0u, count)));
    return count;
  }
  if (file_) {
    file_->clear();
    file_->seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    file_->read(reinterpret_cast<char *>(dst.data()), static_cast<std::streamsize>(count));
    if (file_->gcount() != static_cast<std::streamsize>(count))
      return std::unexpected(Error{ErrorCategory::IoFailure, "Short read from asset file"});
  } else {
    const std::span<const u8> source = owned_.empty() ? view_ : std::span<const u8>(owned_);
    std::copy_n(source.data() + offset, count, dst.data());
  }
  return count;
}

Result<AssetReader> Assets::OpenReader(std::string_view virtual_path) const {
  auto norm = NormalizeVirtualPath(virtual_path, /*allow_empty=*/false,
                                   /*allow_trailing_slash=*/false);
  if (!norm) {
    return std::unexpected(std::move(norm.error()));
  }

  std::shared_lock<std::shared_mutex> lock(mutex_);
  for (const Mount &m : mounts_) {
    const auto rel = StripMountPrefix(m.mount_prefix, *norm);
    if (!rel)
      continue;

    AssetReader reader;
    if (m.zip != nullptr) {
      if (!m.zip->Contains(*rel))
        continue;
      if (auto view = m.zip->ViewEntrySpan(*rel)) {
        reader.zip_ = m.zip;
        reader.view_ = *view;
        reader.size_ = view->size();
      } else if (view.error().category == ErrorCategory::UnsupportedFormat) {
        if (auto range = m.zip->LocateStoredEntry(*rel)) {
          reader.zip_ = m.zip;
          reader.zip_entry_offset_ = range->data_offset;
          reader.size_ = range->size;
          reader.zip_streamed_ = true;
        } else if (range.error().category == ErrorCategory::UnsupportedFormat) {
          auto data = m.zip->ReadEntry(*rel);
          if (!data)
            return std::unexpected(std::move(data.error()));
          reader.owned_ = std::move(*data);
          reader.size_ = reader.owned_.size();
        } else {
          return std::unexpected(std::move(range.error()));
        }
      } else {
        return std::unexpected(std::move(view.error()));
      }
      return reader;
    }

#if !defined(_WIN32)
    auto opened = OpenContainedRegularFilePosix(m.canonical_root, *rel);
    if (!opened)
      return std::unexpected(std::move(opened.error()));
    if (opened->fd < 0)
      continue;
    reader.native_fd_ = static_cast<std::intptr_t>(opened->fd);
    reader.size_ = opened->size;
    return reader;
#else
    auto resolved = ResolveContainedPath(m.canonical_root, *rel);
    if (!resolved)
      return std::unexpected(std::move(resolved.error()));
    std::error_code ec;
    if (!std::filesystem::is_regular_file(*resolved, ec))
      continue;
    const auto size = std::filesystem::file_size(*resolved, ec);
    reader.file_ = std::make_unique<std::ifstream>(*resolved, std::ios::binary);
    if (ec || !reader.file_->is_open())
      return std::unexpected(
          Error{ErrorCategory::IoFailure, "Failed to open asset: '" + *norm + "'"});
    reader.size_ = static_cast<u64>(size);
    return reader;
#endif
  }

  return std::unexpected(Error{ErrorCategory::FileNotFound, "Asset not found: '" + *norm + "'"});
}

Result<std::string> Assets::ReadText(std::string_view virtual_path,
                                     AssetAttribution *out_attr) const {
  auto bytes = ReadBytes(virtual_path, out_attr);
  if (!bytes) {
    return std::unexpected(std::move(bytes.error()));
  }
  return std::string(reinterpret_cast<const char *>(bytes->data()), bytes->size());
}

Result<std::vector<std::string>> Assets::Enumerate(std::string_view prefix) const {
  auto norm_prefix = NormalizeVirtualPath(prefix, /*allow_empty=*/true,
                                          /*allow_trailing_slash=*/true);
  if (!norm_prefix) {
    return std::unexpected(std::move(norm_prefix.error()));
  }

  std::set<std::string> unique_paths;

  std::shared_lock<std::shared_mutex> lock(mutex_);
  for (const Mount &m : mounts_) {
    if (m.zip != nullptr) {
      for (const std::string &entry : m.zip->ListEntries()) {
        std::string full_vpath = m.mount_prefix.empty() ? entry : (m.mount_prefix + "/" + entry);
        if (MatchesPrefix(*norm_prefix, full_vpath)) {
          unique_paths.insert(std::move(full_vpath));
        }
      }
      continue;
    }

    std::error_code ec;
    auto it = std::filesystem::recursive_directory_iterator(
        PathFromUtf8<std::filesystem::path>(m.canonical_root),
        std::filesystem::directory_options::none, ec);
    if (ec) {
      return std::unexpected(
          Error{ErrorCategory::IoFailure,
                "Failed to enumerate mount directory '" + m.canonical_root + "'"});
    }

    const auto end = std::filesystem::recursive_directory_iterator{};
    for (; it != end; it.increment(ec)) {
      if (ec) {
        return std::unexpected(
            Error{ErrorCategory::IoFailure,
                  "I/O error while enumerating mount directory '" + m.canonical_root + "'"});
      }

      const std::filesystem::path &entry_path = it->path();
      const auto sym_st = it->symlink_status(ec);
      if (ec) {
        return std::unexpected(
            Error{ErrorCategory::IoFailure,
                  "Failed to stat entry during enumeration: '" + Utf8(entry_path) + "'"});
      }

      const auto resolved = std::filesystem::weakly_canonical(entry_path, ec);
      if (ec ||
          !IsPathWithinRoot(PathFromUtf8<std::filesystem::path>(m.canonical_root), resolved)) {
        return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                     "Security violation: symlink or path escapes mount root "
                                     "during enumeration: '" +
                                         Utf8(entry_path) + "'"});
      }

      const bool is_reg = std::filesystem::is_symlink(sym_st)
                              ? std::filesystem::is_regular_file(resolved, ec)
                              : std::filesystem::is_regular_file(sym_st);
      if (!is_reg) {
        continue;
      }

      const auto rel = std::filesystem::relative(
          entry_path, PathFromUtf8<std::filesystem::path>(m.canonical_root), ec);
      if (ec) {
        return std::unexpected(Error{ErrorCategory::IoFailure,
                                     "Failed to compute relative path during enumeration: '" +
                                         Utf8(entry_path) + "'"});
      }

      const auto rel_u8 = rel.generic_u8string();
      const std::string rel_str(rel_u8.begin(), rel_u8.end());
      std::string full_vpath = m.mount_prefix.empty() ? rel_str : (m.mount_prefix + "/" + rel_str);
      if (MatchesPrefix(*norm_prefix, full_vpath)) {
        unique_paths.insert(std::move(full_vpath));
      }
    }
  }

  return std::vector<std::string>(unique_paths.begin(), unique_paths.end());
}

Result<PatchedJsonResult> Assets::ResolvePatchedJson(std::string_view virtual_path,
                                                     u32 max_depth) const {
  std::shared_lock<std::shared_mutex> lock(mutex_);
  max_depth = std::min(max_depth, 128u);
  size_t remaining_documents = 4096;
  JsonBudget budget{};
  using StringSet =
      std::unordered_set<std::string, base::TransparentStringHash, base::TransparentStringEqual>;
  StringSet active_mixins;
  base::StringMap<nlohmann::json> mixin_cache;
  struct RawPatched {
    nlohmann::json value;
    std::vector<std::string> applied_packs;
  };

  auto resolve_impl = [&](auto &&self, std::string_view vpath, u32 depth) -> Result<RawPatched> {
    if (!remaining_documents)
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument, "Mixin expansion budget exceeded"});
    --remaining_documents;
    if (depth > max_depth) {
      return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                   "JSON patch / $mixins resolution exceeded max depth of " +
                                       std::to_string(max_depth)});
    }

    auto norm = NormalizeVirtualPath(vpath, /*allow_empty=*/false,
                                     /*allow_trailing_slash=*/false);
    if (!norm) {
      return std::unexpected(std::move(norm.error()));
    }

    if (!active_mixins.insert(*norm).second) {
      return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                   "Cyclic $mixins reference detected at '" + *norm + "'"});
    }
    struct MixinScopeGuard {
      StringSet &set;
      std::string key;
      ~MixinScopeGuard() { set.erase(key); }
    } mixin_guard{active_mixins, *norm};

    if (depth > 0u) {
      const auto cached = mixin_cache.find(*norm);
      if (cached != mixin_cache.end()) {
        VoidResult depth_ok = CheckJsonDepth(cached->second, depth, max_depth);
        if (!depth_ok) {
          return std::unexpected(std::move(depth_ok.error()));
        }
        if (!ChargeJsonNodes(cached->second, budget)) {
          return std::unexpected(
              Error{ErrorCategory::InvalidArgument, "Mixin expansion budget exceeded"});
        }
        RawPatched hit{};
        hit.value = cached->second;
        return hit;
      }
    }

    auto parse_mixin_paths = [](const nlohmann::json &mx) -> Result<std::vector<std::string>> {
      std::vector<std::string> paths;
      if (mx.is_string()) {
        paths.push_back(mx.get<std::string>());
      } else if (mx.is_array()) {
        for (const auto &item : mx) {
          if (!item.is_string()) {
            return std::unexpected(
                Error{ErrorCategory::ParseFailure, "'$mixins' array entries must be strings"});
          }
          paths.push_back(item.get<std::string>());
        }
      } else {
        return std::unexpected(
            Error{ErrorCategory::ParseFailure, "'$mixins' must be a string or array of strings"});
      }
      return paths;
    };

    auto expand_mixins = [&](auto &&expand_self, nlohmann::json &node,
                             u32 cur_depth) -> VoidResult {
      if (!budget.remaining_nodes)
        return std::unexpected(Error{ErrorCategory::InvalidArgument, "JSON node budget exceeded"});
      --budget.remaining_nodes;
      if (cur_depth > max_depth) {
        return std::unexpected(
            Error{ErrorCategory::InvalidArgument,
                  "JSON $mixins expansion exceeded max depth of " + std::to_string(max_depth)});
      }

      if (node.is_object()) {
        if (node.contains("$mixins")) {
          MOSAIC_TRY_ASSIGN(const auto mixin_paths, parse_mixin_paths(node["$mixins"]));

          nlohmann::json base = nlohmann::json::object();
          for (const std::string &mp : mixin_paths) {
            auto mx_res = self(self, mp, cur_depth + 1);
            if (!mx_res) {
              return std::unexpected(std::move(mx_res.error()));
            }
            VoidResult merged =
                ApplyMergePatch(base, mx_res->value, cur_depth + 1, max_depth, budget);
            if (!merged) {
              return merged;
            }
          }

          nlohmann::json own = std::move(node);
          own.erase("$mixins");
          for (auto &[key, val] : own.items()) {
            (void)key;
            VoidResult r = expand_self(expand_self, val, cur_depth + 1);
            if (!r)
              return r;
          }

          VoidResult merged = ApplyMergePatch(base, own, cur_depth + 1, max_depth, budget);
          if (!merged) {
            return merged;
          }
          node = std::move(base);
          return {};
        }

        for (auto &[key, val] : node.items()) {
          (void)key;
          VoidResult r = expand_self(expand_self, val, cur_depth + 1);
          if (!r)
            return r;
        }
      } else if (node.is_array()) {
        for (auto &el : node) {
          VoidResult r = expand_self(expand_self, el, cur_depth + 1);
          if (!r)
            return r;
        }
      }
      return {};
    };

    RawPatched result;
    bool has_base = false;

    /* mounts_ is sorted descending; reverse-iterate so lowest priority is base
       and higher-priority packs apply as RFC 7396 overlays in ascending order. */
    for (auto mount_it = mounts_.rbegin(); mount_it != mounts_.rend(); ++mount_it) {
      const Mount &m = *mount_it;
      const auto rel = StripMountPrefix(m.mount_prefix, *norm);
      if (!rel)
        continue;

      std::vector<u8> raw_bytes;
      if (m.zip != nullptr) {
        if (!m.zip->Contains(*rel)) {
          continue;
        }
        auto data = m.zip->ReadEntry(*rel);
        if (!data) {
          return std::unexpected(std::move(data.error()));
        }
        raw_bytes = std::move(*data);
      } else {
        auto maybe_data = ReadContainedDirectoryFile(m.canonical_root, *rel);
        if (!maybe_data) {
          return std::unexpected(std::move(maybe_data.error()));
        }
        if (!maybe_data->has_value()) {
          continue;
        }
        raw_bytes = std::move(**maybe_data);
      }

      const std::string_view text(reinterpret_cast<const char *>(raw_bytes.data()),
                                  raw_bytes.size());
      const std::size_t remaining_depth = static_cast<std::size_t>(max_depth - depth) + 1u;
      nlohmann::json doc = mosaic::detail::ParseBoundedJson(
          text, remaining_depth, budget.remaining_nodes, &budget.remaining_nodes);
      if (doc.is_discarded()) {
        return std::unexpected(
            Error{ErrorCategory::ParseFailure,
                  "Invalid JSON in pack '" + m.pack_id + "' at '" + *norm + "'"});
      }
      if (!ChargeJsonBytes(doc, budget.remaining_bytes)) {
        return std::unexpected(
            Error{ErrorCategory::InvalidArgument, "JSON patch expansion budget exceeded"});
      }

      VoidResult depth_ok = CheckJsonDepth(doc, depth, max_depth);
      if (!depth_ok) {
        return std::unexpected(std::move(depth_ok.error()));
      }

      if (!has_base) {
        VoidResult mx_ok = expand_mixins(expand_mixins, doc, depth);
        if (!mx_ok) {
          return std::unexpected(std::move(mx_ok.error()));
        }
        result.value = std::move(doc);
        has_base = true;
      } else if (doc.is_object() && doc.contains("$mixins")) {
        /* Apply overlay mixins before overlay fields so null deletions and array directives
           inside the overlay still act against the merged lower packs. */
        MOSAIC_TRY_ASSIGN(const auto mixin_paths, parse_mixin_paths(doc["$mixins"]));
        nlohmann::json mixin_base = nlohmann::json::object();
        for (const std::string &mp : mixin_paths) {
          auto mx_res = self(self, mp, depth + 1);
          if (!mx_res)
            return std::unexpected(std::move(mx_res.error()));
          MOSAIC_TRY(ApplyMergePatch(mixin_base, mx_res->value, depth + 1, max_depth, budget));
        }
        doc.erase("$mixins");
        for (auto &[key, val] : doc.items()) {
          (void)key;
          MOSAIC_TRY(expand_mixins(expand_mixins, val, depth + 1));
        }
        MOSAIC_TRY(ApplyMergePatch(result.value, mixin_base, depth, max_depth, budget));
        MOSAIC_TRY(ApplyMergePatch(result.value, doc, depth, max_depth, budget));
      } else {
        if (doc.is_object()) {
          for (auto &[key, val] : doc.items()) {
            (void)key;
            MOSAIC_TRY(expand_mixins(expand_mixins, val, depth + 1));
          }
        } else if (doc.is_array()) {
          for (auto &el : doc)
            MOSAIC_TRY(expand_mixins(expand_mixins, el, depth + 1));
        }
        VoidResult patched = ApplyMergePatch(result.value, doc, depth, max_depth, budget);
        if (!patched) {
          return std::unexpected(std::move(patched.error()));
        }
      }
      result.applied_packs.push_back(m.pack_id);
    }

    if (!has_base) {
      return std::unexpected(
          Error{ErrorCategory::FileNotFound, "JSON asset not found: '" + *norm + "'"});
    }

    if (depth > 0u) {
      mixin_cache.try_emplace(*norm, result.value);
    }
    return result;
  };

  Result<RawPatched> raw = resolve_impl(resolve_impl, virtual_path, 0u);
  if (!raw) {
    return std::unexpected(std::move(raw.error()));
  }
  return PatchedJsonResult{.value = detail::JsonAccess::Adopt(std::move(raw->value)),
                           .applied_packs = std::move(raw->applied_packs)};
}

} /* namespace mosaic */
