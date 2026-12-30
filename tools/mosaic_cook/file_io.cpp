#include "file_io.hpp"

#include <chrono>
#include <fstream>
#include <string>
#include <system_error>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace mosaic::cook {

Result<std::vector<u8>> ReadFileBytes(const fs::path &path) {
  constexpr u64 kMaxCookInputFileBytes = 512ull * 1024ull * 1024ull;
  std::error_code ec;
  const fs::file_status st = fs::status(path, ec);
  if (ec || !fs::exists(st)) {
    return std::unexpected(Error{ErrorCategory::FileNotFound, "File not found: " + path.string()});
  }
  if (!fs::is_regular_file(st)) {
    return std::unexpected(
        Error{ErrorCategory::InvalidArgument, "Path is not a regular file: " + path.string()});
  }
  const u64 file_size = static_cast<u64>(fs::file_size(path, ec));
  if (ec) {
    return std::unexpected(
        Error{ErrorCategory::IoFailure, "Failed to determine file size: " + path.string()});
  }
  if (file_size > kMaxCookInputFileBytes) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                 "File exceeds maximum supported size: " + path.string()});
  }

  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    return std::unexpected(
        Error{ErrorCategory::IoFailure, "Failed to open file for reading: " + path.string()});
  }
  const std::streampos end_pos = in.tellg();
  if (end_pos < 0 || static_cast<u64>(end_pos) > kMaxCookInputFileBytes) {
    return std::unexpected(
        Error{ErrorCategory::IoFailure, "Failed to determine file size: " + path.string()});
  }
  std::vector<u8> out(static_cast<std::size_t>(end_pos));
  in.seekg(0, std::ios::beg);
  if (!out.empty() &&
      !in.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(out.size()))) {
    return std::unexpected(
        Error{ErrorCategory::IoFailure, "Failed to read file bytes: " + path.string()});
  }
  return out;
}

VoidResult CreateParentDirs(const fs::path &path) {
  if (!path.has_parent_path()) {
    return {};
  }
  std::error_code ec;
  fs::create_directories(path.parent_path(), ec);
  if (ec) {
    return std::unexpected(Error{ErrorCategory::IoFailure,
                                 "Failed to create output parent directory: " + ec.message()});
  }
  return {};
}

fs::path MakeSiblingTempPath(const fs::path &target, std::string_view tag) {
#ifdef _WIN32
  const auto pid = static_cast<u64>(GetCurrentProcessId());
#else
  const auto pid = static_cast<u64>(getpid());
#endif
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const std::string filename = target.filename().string() + "." + std::string(tag) + "." +
                               std::to_string(pid) + "." + std::to_string(stamp) + ".tmp";
  return target.has_parent_path() ? (target.parent_path() / filename) : fs::path(filename);
}

VoidResult RenameOver(const fs::path &temp_path, const fs::path &dest_path) {
  std::error_code ec;
#ifdef _WIN32
  if (!MoveFileExW(temp_path.c_str(), dest_path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
    ec = std::error_code(static_cast<int>(GetLastError()), std::system_category());
  }
#else
  fs::rename(temp_path, dest_path, ec);
#endif
  if (ec) {
    return std::unexpected(
        Error{ErrorCategory::IoFailure, "Failed to rename '" + temp_path.string() + "' to '" +
                                            dest_path.string() + "': " + ec.message()});
  }
  return {};
}

VoidResult WriteFileAtomic(const fs::path &dest_path, std::span<const u8> data) {
  MOSAIC_TRY(CreateParentDirs(dest_path));
  ScopedFileCleanup temp_file{MakeSiblingTempPath(dest_path, "mosaic_cook")};
  {
    std::ofstream out(temp_file.path, std::ios::binary | std::ios::trunc);
    if (!out) {
      return std::unexpected(
          Error{ErrorCategory::IoFailure,
                "Failed to open temporary output file: " + temp_file.path.string()});
    }
    if (!data.empty()) {
      out.write(reinterpret_cast<const char *>(data.data()),
                static_cast<std::streamsize>(data.size()));
    }
    out.close();
    if (out.fail()) {
      return std::unexpected(
          Error{ErrorCategory::IoFailure,
                "Failed while writing temporary output file: " + temp_file.path.string()});
    }
  }
  MOSAIC_TRY(RenameOver(temp_file.path, dest_path));
  temp_file.path.clear();
  return {};
}

VoidResult WriteTextAtomic(const fs::path &dest_path, std::string_view text) {
  return WriteFileAtomic(
      dest_path, std::span<const u8>{reinterpret_cast<const u8 *>(text.data()), text.size()});
}

} /* namespace mosaic::cook */
