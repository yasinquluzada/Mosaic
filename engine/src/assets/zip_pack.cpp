#include <mosaic/assets/zip_pack.hpp>
#include "virtual_path_internal.hpp"
#include <mosaic/base/path_arg.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <unordered_set>
#include <utility>

#ifndef ZLIB_CONST
#define ZLIB_CONST
#endif
#include <zlib.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace mosaic {

namespace {

constexpr u32 kLocalFileHeaderSig = 0x04034b50u;
constexpr u32 kCentralDirHeaderSig = 0x02014b50u;
constexpr u32 kEndOfCentralDirSig = 0x06054b50u;

constexpr u16 kMethodStore = 0u;
constexpr u16 kMethodDeflate = 8u;

constexpr u16 kAlignExtraHeaderId = 0xD935u;
constexpr u64 kAlignBoundary = 4096ull;
constexpr u64 kMaxCentralDirBytes = 256ull * 1024ull * 1024ull;
constexpr std::size_t kStreamChunkBytes = 65536u;

constexpr u32 kUnixModeTypeMask = 0170000u;
constexpr u32 kUnixModeSymlink = 0120000u;

[[nodiscard]] u16 ReadU16(std::span<const u8> buf, std::size_t offset) noexcept {
  return static_cast<u16>(static_cast<u16>(buf[offset]) |
                          (static_cast<u16>(buf[offset + 1]) << 8u));
}

[[nodiscard]] u32 ReadU32(std::span<const u8> buf, std::size_t offset) noexcept {
  return static_cast<u32>(buf[offset]) | (static_cast<u32>(buf[offset + 1]) << 8u) |
         (static_cast<u32>(buf[offset + 2]) << 16u) | (static_cast<u32>(buf[offset + 3]) << 24u);
}

void AppendU16(std::vector<u8> &out, u16 v) {
  out.push_back(static_cast<u8>(v & 0xFFu));
  out.push_back(static_cast<u8>((v >> 8u) & 0xFFu));
}

void AppendU32(std::vector<u8> &out, u32 v) {
  out.push_back(static_cast<u8>(v & 0xFFu));
  out.push_back(static_cast<u8>((v >> 8u) & 0xFFu));
  out.push_back(static_cast<u8>((v >> 16u) & 0xFFu));
  out.push_back(static_cast<u8>((v >> 24u) & 0xFFu));
}

void WriteLe32(u8 *dst, u32 v) noexcept {
  dst[0] = static_cast<u8>(v & 0xFFu);
  dst[1] = static_cast<u8>((v >> 8u) & 0xFFu);
  dst[2] = static_cast<u8>((v >> 16u) & 0xFFu);
  dst[3] = static_cast<u8>((v >> 24u) & 0xFFu);
}

[[nodiscard]] u32 ComputeCrc32(std::span<const u8> data) noexcept {
  uLong crc = ::crc32(0L, Z_NULL, 0);
  std::size_t remaining = data.size();
  const u8 *ptr = data.data();
  constexpr std::size_t kMaxChunk = static_cast<std::size_t>(std::numeric_limits<uInt>::max());
  while (remaining > 0) {
    const uInt chunk = static_cast<uInt>(std::min(remaining, kMaxChunk));
    crc = ::crc32(crc, ptr, chunk);
    ptr += chunk;
    remaining -= chunk;
  }
  return static_cast<u32>(crc);
}

[[nodiscard]] VoidResult ValidateZipEntryPath(std::string_view path, bool allow_trailing_slash) {
  mosaic::detail::VirtualPathOptions opts{};
  opts.allow_empty = false;
  opts.allow_trailing_slash = allow_trailing_slash;
  opts.single_trailing_slash_only = true;
  opts.max_length = std::numeric_limits<u16>::max();
  opts.error_category = ErrorCategory::InvalidArgument;
  opts.label = "ZIP entry path";
  return mosaic::detail::ValidateVirtualPath(path, opts);
}

struct DeflateGuard {
  z_stream *zs = nullptr;
  ~DeflateGuard() {
    if (zs != nullptr) {
      ::deflateEnd(zs);
    }
  }
};

struct InflateGuard {
  z_stream *zs = nullptr;
  ~InflateGuard() {
    if (zs != nullptr) {
      ::inflateEnd(zs);
    }
  }
};

constexpr u64 kUncachedDataOffset = std::numeric_limits<u64>::max();

[[nodiscard]] Result<std::vector<u8>> InflateRawAndVerifyCrc(std::span<const u8> compressed,
                                                             u64 expected_uncompressed,
                                                             u64 max_uncompressed_bytes,
                                                             u32 expected_crc32,
                                                             std::string_view entry_path) {
  z_stream zs{};
  const int init_rc = ::inflateInit2(&zs, -MAX_WBITS);
  if (init_rc != Z_OK) {
    return std::unexpected(Error{ErrorCategory::IoFailure, "zlib inflateInit2 failed"});
  }
  InflateGuard guard{&zs};

  const u64 hard_limit = std::min(expected_uncompressed, max_uncompressed_bytes);

  std::vector<u8> output;
  output.reserve(static_cast<std::size_t>(std::min<u64>(hard_limit, 65536ull)));

  std::array<u8, 65536> chunk{};
  std::size_t in_offset = 0;
  constexpr std::size_t kMaxUInt = static_cast<std::size_t>(std::numeric_limits<uInt>::max());
  uLong running_crc = ::crc32(0L, Z_NULL, 0);

  int rc = Z_OK;
  while (rc != Z_STREAM_END) {
    if (zs.avail_in == 0 && in_offset < compressed.size()) {
      const std::size_t take = std::min(compressed.size() - in_offset, kMaxUInt);
      zs.next_in = compressed.data() + in_offset;
      zs.avail_in = static_cast<uInt>(take);
      in_offset += take;
    }

    zs.next_out = chunk.data();
    zs.avail_out = static_cast<uInt>(chunk.size());

    rc = ::inflate(&zs, Z_NO_FLUSH);
    if (rc != Z_OK && rc != Z_STREAM_END) {
      return std::unexpected(Error{ErrorCategory::ParseFailure,
                                   "zlib inflate failed with code " + std::to_string(rc)});
    }

    const std::size_t produced = chunk.size() - static_cast<std::size_t>(zs.avail_out);
    if (produced > 0) {
      if (static_cast<u64>(output.size()) + static_cast<u64>(produced) > hard_limit) {
        return std::unexpected(
            Error{ErrorCategory::InvalidArgument,
                  "ZIP entry inflated size exceeds declared or configured limit"});
      }
      /* Fused CRC-32 accumulation while chunk is hot in L1 cache. */
      running_crc = ::crc32(running_crc, chunk.data(), static_cast<uInt>(produced));
      output.insert(output.end(), chunk.begin(),
                    chunk.begin() + static_cast<std::ptrdiff_t>(produced));
    }

    if (rc == Z_OK && zs.avail_in == 0 && produced == 0) {
      return std::unexpected(
          Error{ErrorCategory::ParseFailure, "Truncated or corrupt deflate stream in ZIP entry"});
    }
  }

  if (static_cast<u64>(output.size()) != expected_uncompressed) {
    return std::unexpected(
        Error{ErrorCategory::ParseFailure,
              "ZIP entry inflated size does not match header uncompressed size"});
  }

  if (static_cast<u32>(running_crc) != expected_crc32) {
    return std::unexpected(Error{ErrorCategory::ParseFailure, "CRC-32 mismatch for ZIP entry '" +
                                                                  std::string(entry_path) + "'"});
  }

  return output;
}

constexpr std::intptr_t kInvalidNativeHandle = -1;

struct OpenedHandle {
  std::intptr_t handle = kInvalidNativeHandle;
  bool not_found = false;
};

[[nodiscard]] OpenedHandle OpenReadOnlyHandle(const std::filesystem::path &path) noexcept {
#if defined(_WIN32)
  const HANDLE handle =
      ::CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                    OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (handle == INVALID_HANDLE_VALUE) {
    const DWORD err = ::GetLastError();
    const bool missing = (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND);
    return OpenedHandle{kInvalidNativeHandle, missing};
  }
  return OpenedHandle{reinterpret_cast<std::intptr_t>(handle), false};
#else
  int fd = -1;
  do {
    fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK
#ifdef O_CLOEXEC
                                  | O_CLOEXEC
#endif
    );
  } while (fd < 0 && errno == EINTR);
  if (fd < 0) {
    const bool missing = (errno == ENOENT || errno == ENOTDIR);
    return OpenedHandle{kInvalidNativeHandle, missing};
  }
  return OpenedHandle{static_cast<std::intptr_t>(fd), false};
#endif
}

[[nodiscard]] Result<u64> QueryRegularFileSize(std::intptr_t handle, std::string_view path_sv) {
#if defined(_WIN32)
  const HANDLE h = reinterpret_cast<HANDLE>(handle);
  if (::GetFileType(h) != FILE_TYPE_DISK) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                 "ZIP path is not a regular file: '" + std::string(path_sv) + "'"});
  }
  LARGE_INTEGER li{};
  if (!::GetFileSizeEx(h, &li) || li.QuadPart < 0) {
    return std::unexpected(Error{ErrorCategory::IoFailure,
                                 "Failed to query ZIP file size: '" + std::string(path_sv) + "'"});
  }
  return static_cast<u64>(li.QuadPart);
#else
  struct stat st {};
  if (::fstat(static_cast<int>(handle), &st) != 0) {
    return std::unexpected(Error{ErrorCategory::IoFailure, "Failed to query ZIP file status: '" +
                                                               std::string(path_sv) + "'"});
  }
  if (!S_ISREG(st.st_mode)) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                 "ZIP path is not a regular file: '" + std::string(path_sv) + "'"});
  }
  if (st.st_size < 0) {
    return std::unexpected(Error{ErrorCategory::IoFailure,
                                 "Invalid negative ZIP file size: '" + std::string(path_sv) + "'"});
  }
  return static_cast<u64>(st.st_size);
#endif
}

void CloseReadOnlyHandle(std::intptr_t handle) noexcept {
  if (handle == kInvalidNativeHandle) {
    return;
  }
#if defined(_WIN32)
  ::CloseHandle(reinterpret_cast<HANDLE>(handle));
#else
  int rc = 0;
  do {
    rc = ::close(static_cast<int>(handle));
  } while (rc < 0 && errno == EINTR);
#endif
}

void UnmapReadOnlyFile(const u8 *data, std::size_t size, std::intptr_t mapping_handle) noexcept {
#if defined(_WIN32)
  if (data != nullptr) {
    ::UnmapViewOfFile(data);
  }
  if (mapping_handle != kInvalidNativeHandle) {
    ::CloseHandle(reinterpret_cast<HANDLE>(mapping_handle));
  }
  (void)size;
#else
  if (mapping_handle != kInvalidNativeHandle && size > 0u) {
    ::munmap(reinterpret_cast<void *>(mapping_handle), size);
  }
  (void)data;
#endif
}

struct NativeHandleGuard {
  std::intptr_t handle = kInvalidNativeHandle;
  ~NativeHandleGuard() { CloseReadOnlyHandle(handle); }
  std::intptr_t Release() noexcept { return std::exchange(handle, kInvalidNativeHandle); }
};

/* Thread-safe positional read using POSIX pread() or Win32 ReadFile() with
 * OVERLAPPED offset (no shared file-pointer mutation, no mutex required).
 * Falls back cleanly to std::ifstream if the persistent handle is closed. */
[[nodiscard]] bool ReadAtExact(std::intptr_t handle, const std::string &fallback_path, u64 offset,
                               u8 *dst, std::size_t size) {
  if (size == 0u) {
    return true;
  }
  if (handle != kInvalidNativeHandle) {
    std::size_t remaining = size;
    u64 cur_offset = offset;
    u8 *ptr = dst;
#if defined(_WIN32)
    constexpr std::size_t kMaxWinChunk = 0x7FFFFFFFu;
    while (remaining > 0u) {
      const DWORD chunk = static_cast<DWORD>(std::min(remaining, kMaxWinChunk));
      OVERLAPPED ov{};
      ov.Offset = static_cast<DWORD>(cur_offset & 0xFFFFFFFFull);
      ov.OffsetHigh = static_cast<DWORD>((cur_offset >> 32u) & 0xFFFFFFFFull);
      DWORD bytes_read = 0;
      if (!::ReadFile(reinterpret_cast<HANDLE>(handle), ptr, chunk, &bytes_read, &ov) ||
          bytes_read == 0) {
        return false;
      }
      ptr += bytes_read;
      cur_offset += static_cast<u64>(bytes_read);
      remaining -= static_cast<std::size_t>(bytes_read);
    }
    return true;
#else
    while (remaining > 0u) {
      const ssize_t n =
          ::pread(static_cast<int>(handle), ptr, remaining, static_cast<off_t>(cur_offset));
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        return false;
      }
      if (n == 0) {
        return false;
      }
      const std::size_t got = static_cast<std::size_t>(n);
      ptr += got;
      cur_offset += static_cast<u64>(got);
      remaining -= got;
    }
    return true;
#endif
  }

  std::ifstream ifs(PathFromUtf8<std::filesystem::path>(fallback_path), std::ios::binary);
  if (!ifs.is_open()) {
    return false;
  }
  ifs.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
  ifs.read(reinterpret_cast<char *>(dst), static_cast<std::streamsize>(size));
  return ifs.good();
}

[[nodiscard]] bool ReadSourceAt(bool is_memory, std::span<const u8> mem_span, std::intptr_t handle,
                                const std::string &fallback_path, u64 offset, u8 *dst,
                                std::size_t size) {
  if (size == 0u) {
    return true;
  }
  if (is_memory) {
    if (offset > static_cast<u64>(mem_span.size()) ||
        static_cast<u64>(size) > static_cast<u64>(mem_span.size()) - offset) {
      return false;
    }
    std::memcpy(dst, mem_span.data() + static_cast<std::size_t>(offset), size);
    return true;
  }
  return ReadAtExact(handle, fallback_path, offset, dst, size);
}

struct WrittenEntry {
  std::string path;
  u16 method = 0;
  u32 crc = 0;
  u32 compressed_size = 0;
  u32 uncompressed_size = 0;
  u32 local_header_offset = 0;
};

} /* namespace */

struct ZipStreamWriter::Impl {
  std::ofstream ofs;
  std::string output_path;
  u64 current_offset = 0;
  bool active = false;
  bool finished = false;
  std::unordered_set<std::string, base::TransparentStringHash, base::TransparentStringEqual>
      seen_paths;
  std::vector<WrittenEntry> cd_entries;

  Impl() = default;
  ~Impl() { Discard(); }

  /* The archive is built beside the target and renamed over it by Finish. */
  [[nodiscard]] std::filesystem::path TempPath() const {
    return PathFromUtf8<std::filesystem::path>(output_path + ".tmp");
  }
  void Discard() noexcept {
    if (active) {
      ofs.close();
      std::error_code ec;
      std::filesystem::remove(TempPath(), ec);
      active = false;
    }
  }

  [[nodiscard]] VoidResult WriteLocalHeader(std::string_view entry_path, bool align_4k, u16 method,
                                            u64 &out_lfh_offset, u64 &out_header_bytes) {
    if (!active || finished || !ofs.is_open()) {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument, "ZipStreamWriter is not open; call Begin() first"});
    }
    if (cd_entries.size() >= std::numeric_limits<u16>::max()) {
      return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                   "ZIP archive exceeds maximum 65535 entries for standard PKZIP"});
    }
    VoidResult valid = ValidateZipEntryPath(entry_path, /*allow_trailing_slash=*/false);
    if (!valid) {
      return valid;
    }
    if (seen_paths.contains(entry_path)) {
      return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                   "Duplicate ZIP entry path: '" + std::string(entry_path) + "'"});
    }
    if (current_offset > std::numeric_limits<u32>::max()) {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument, "ZIP archive offset exceeds 32-bit PKZIP limit"});
    }

    const u16 name_len = static_cast<u16>(entry_path.size());

    /* Optional 4 KB data alignment via a valid PKZIP extra field (header ID
     * 0xD935). */
    std::vector<u8> extra;
    if (align_4k) {
      const u64 unaligned_data_offset = current_offset + 30ull + static_cast<u64>(name_len);
      const u64 rem = unaligned_data_offset % kAlignBoundary;
      if (rem != 0ull) {
        u64 pad = kAlignBoundary - rem;
        if (pad < 4ull) {
          pad += kAlignBoundary;
        }
        extra.reserve(static_cast<std::size_t>(pad));
        AppendU16(extra, kAlignExtraHeaderId);
        AppendU16(extra, static_cast<u16>(pad - 4ull));
        extra.resize(static_cast<std::size_t>(pad), 0u);
      }
    }

    std::vector<u8> lfh;
    lfh.reserve(30u + entry_path.size() + extra.size());
    AppendU32(lfh, kLocalFileHeaderSig);
    AppendU16(lfh, 20u); /* version needed to extract (2.0) */
    AppendU16(lfh, 0u);  /* general purpose bit flag */
    AppendU16(lfh, method);
    AppendU16(lfh, 0u); /* mod time */
    AppendU16(lfh, 0u); /* mod date */
    AppendU32(lfh, 0u); /* placeholder crc32, patched after streaming */
    AppendU32(lfh, 0u); /* placeholder compressed_size */
    AppendU32(lfh, 0u); /* placeholder uncompressed_size */
    AppendU16(lfh, name_len);
    AppendU16(lfh, static_cast<u16>(extra.size()));
    lfh.insert(lfh.end(), entry_path.begin(), entry_path.end());
    lfh.insert(lfh.end(), extra.begin(), extra.end());

    ofs.write(reinterpret_cast<const char *>(lfh.data()), static_cast<std::streamsize>(lfh.size()));
    if (!ofs.good()) {
      return std::unexpected(
          Error{ErrorCategory::IoFailure, "Failed writing ZIP local file header to archive"});
    }

    out_lfh_offset = current_offset;
    out_header_bytes = static_cast<u64>(lfh.size());
    return {};
  }

  [[nodiscard]] VoidResult PatchAndRecord(std::string entry_path, u16 method, u64 lfh_offset,
                                          u64 end_offset, u32 crc, u32 compressed_size,
                                          u32 uncompressed_size) {
    std::array<u8, 12> patch{};
    WriteLe32(patch.data(), crc);
    WriteLe32(patch.data() + 4u, compressed_size);
    WriteLe32(patch.data() + 8u, uncompressed_size);

    ofs.seekp(static_cast<std::streamoff>(lfh_offset + 14ull), std::ios::beg);
    ofs.write(reinterpret_cast<const char *>(patch.data()),
              static_cast<std::streamsize>(patch.size()));
    ofs.seekp(static_cast<std::streamoff>(end_offset), std::ios::beg);
    if (!ofs.good()) {
      return std::unexpected(
          Error{ErrorCategory::IoFailure, "Failed patching ZIP local file header after streaming"});
    }

    seen_paths.insert(entry_path);
    cd_entries.push_back(WrittenEntry{
        .path = std::move(entry_path),
        .method = method,
        .crc = crc,
        .compressed_size = compressed_size,
        .uncompressed_size = uncompressed_size,
        .local_header_offset = static_cast<u32>(lfh_offset),
    });
    current_offset = end_offset;
    return {};
  }
};

ZipStreamWriter::ZipStreamWriter() : impl_(std::make_unique<Impl>()) {}
ZipStreamWriter::ZipStreamWriter(ZipStreamWriter &&other) noexcept = default;
ZipStreamWriter &ZipStreamWriter::operator=(ZipStreamWriter &&other) noexcept = default;
ZipStreamWriter::~ZipStreamWriter() = default;

VoidResult ZipStreamWriter::Begin(std::string_view output_path_sv) {
  if (!impl_) {
    impl_ = std::make_unique<Impl>();
  }
  impl_->Discard();
  impl_->ofs.clear();
  impl_->seen_paths.clear();
  impl_->cd_entries.clear();
  impl_->current_offset = 0;
  impl_->finished = false;
  impl_->output_path = output_path_sv;

  impl_->ofs.open(impl_->TempPath(), std::ios::binary | std::ios::trunc);
  if (!impl_->ofs.is_open()) {
    return std::unexpected(
        Error{ErrorCategory::IoFailure,
              "Failed to open output ZIP archive for streaming: '" + impl_->output_path + "'"});
  }
  impl_->active = true;
  return {};
}

VoidResult ZipStreamWriter::AddFileFromDisk(std::string_view entry_path,
                                            std::string_view disk_path_sv, bool align_4k,
                                            bool compress) {
  if (!impl_) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument, "ZipStreamWriter is not open"});
  }

  const auto disk_path = PathFromUtf8<std::filesystem::path>(disk_path_sv);
  std::ifstream ifs(disk_path, std::ios::binary);
  if (!ifs.is_open()) {
    return std::unexpected(
        Error{ErrorCategory::IoFailure,
              "Failed to open source file for ZIP streaming: '" + std::string(disk_path_sv) + "'"});
  }

  const u16 method = compress ? kMethodDeflate : kMethodStore;
  u64 lfh_offset = 0;
  u64 header_bytes = 0;
  VoidResult hdr_rc =
      impl_->WriteLocalHeader(entry_path, align_4k, method, lfh_offset, header_bytes);
  if (!hdr_rc) {
    return hdr_rc;
  }

  std::array<u8, kStreamChunkBytes> in_buf{};
  uLong crc = ::crc32(0L, Z_NULL, 0);
  u64 uncompressed_bytes = 0;
  u64 compressed_bytes = 0;
  constexpr u64 kMaxU32 = static_cast<u64>(std::numeric_limits<u32>::max());

  if (!compress) {
    while (ifs) {
      ifs.read(reinterpret_cast<char *>(in_buf.data()),
               static_cast<std::streamsize>(in_buf.size()));
      const std::streamsize got = ifs.gcount();
      if (got > 0) {
        const u64 got_u64 = static_cast<u64>(got);
        if (got_u64 > kMaxU32 - uncompressed_bytes) {
          return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                       "ZIP entry exceeds 4 GiB standard PKZIP size limit: '" +
                                           std::string(entry_path) + "'"});
        }
        crc = ::crc32(crc, in_buf.data(), static_cast<uInt>(got));
        impl_->ofs.write(reinterpret_cast<const char *>(in_buf.data()), got);
        if (!impl_->ofs.good()) {
          return std::unexpected(Error{ErrorCategory::IoFailure,
                                       "Failed streaming stored ZIP entry payload to archive"});
        }
        uncompressed_bytes += got_u64;
        compressed_bytes += got_u64;
      }
      if (!ifs.eof() && ifs.fail()) {
        return std::unexpected(
            Error{ErrorCategory::IoFailure, "Failed reading source file during ZIP streaming: '" +
                                                std::string(disk_path_sv) + "'"});
      }
    }
  } else {
    z_stream zs{};
    const int init_rc =
        ::deflateInit2(&zs, Z_DEFAULT_COMPRESSION, Z_DEFLATED, -MAX_WBITS, 8, Z_DEFAULT_STRATEGY);
    if (init_rc != Z_OK) {
      return std::unexpected(Error{ErrorCategory::IoFailure, "zlib deflateInit2 failed"});
    }
    DeflateGuard guard{&zs};

    std::array<u8, kStreamChunkBytes> out_buf{};
    bool eof = false;
    int rc = Z_OK;

    do {
      if (zs.avail_in == 0 && !eof) {
        ifs.read(reinterpret_cast<char *>(in_buf.data()),
                 static_cast<std::streamsize>(in_buf.size()));
        const std::streamsize got = ifs.gcount();
        if (!ifs.eof() && ifs.fail()) {
          return std::unexpected(
              Error{ErrorCategory::IoFailure, "Failed reading source file during ZIP deflate: '" +
                                                  std::string(disk_path_sv) + "'"});
        }
        if (got > 0) {
          const u64 got_u64 = static_cast<u64>(got);
          if (got_u64 > kMaxU32 - uncompressed_bytes) {
            return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                         "ZIP entry exceeds 4 GiB standard PKZIP size limit: '" +
                                             std::string(entry_path) + "'"});
          }
          crc = ::crc32(crc, in_buf.data(), static_cast<uInt>(got));
          uncompressed_bytes += got_u64;
          zs.next_in = in_buf.data();
          zs.avail_in = static_cast<uInt>(got);
        }
        if (ifs.eof() || got == 0) {
          eof = true;
        }
      }

      const int flush = (eof && zs.avail_in == 0) ? Z_FINISH : Z_NO_FLUSH;
      zs.next_out = out_buf.data();
      zs.avail_out = static_cast<uInt>(out_buf.size());

      rc = ::deflate(&zs, flush);
      if (rc != Z_OK && rc != Z_STREAM_END && rc != Z_BUF_ERROR) {
        return std::unexpected(
            Error{ErrorCategory::IoFailure, "zlib deflate failed with code " + std::to_string(rc)});
      }

      const std::size_t produced = out_buf.size() - static_cast<std::size_t>(zs.avail_out);
      if (produced > 0u) {
        const u64 prod_u64 = static_cast<u64>(produced);
        if (prod_u64 > kMaxU32 - compressed_bytes) {
          return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                       "Compressed ZIP entry exceeds 32-bit PKZIP size limit: '" +
                                           std::string(entry_path) + "'"});
        }
        impl_->ofs.write(reinterpret_cast<const char *>(out_buf.data()),
                         static_cast<std::streamsize>(produced));
        if (!impl_->ofs.good()) {
          return std::unexpected(Error{ErrorCategory::IoFailure,
                                       "Failed streaming deflated ZIP entry payload to archive"});
        }
        compressed_bytes += prod_u64;
      }
    } while (rc != Z_STREAM_END);
  }

  const u64 end_offset = lfh_offset + header_bytes + compressed_bytes;
  return impl_->PatchAndRecord(std::string(entry_path), method, lfh_offset, end_offset,
                               static_cast<u32>(crc), static_cast<u32>(compressed_bytes),
                               static_cast<u32>(uncompressed_bytes));
}

VoidResult ZipStreamWriter::AddBytes(std::string_view entry_path, std::span<const u8> data,
                                     bool align_4k, bool compress) {
  if (!impl_) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument, "ZipStreamWriter is not open"});
  }
  constexpr u64 kMaxU32 = static_cast<u64>(std::numeric_limits<u32>::max());
  if (static_cast<u64>(data.size()) > kMaxU32) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                 "ZIP entry exceeds 4 GiB standard PKZIP size limit: '" +
                                     std::string(entry_path) + "'"});
  }

  const u16 method = compress ? kMethodDeflate : kMethodStore;
  u64 lfh_offset = 0;
  u64 header_bytes = 0;
  VoidResult hdr_rc =
      impl_->WriteLocalHeader(entry_path, align_4k, method, lfh_offset, header_bytes);
  if (!hdr_rc) {
    return hdr_rc;
  }

  const u32 crc = ComputeCrc32(data);
  const u32 uncompressed_bytes = static_cast<u32>(data.size());
  u64 compressed_bytes = 0;

  if (!compress) {
    if (!data.empty()) {
      impl_->ofs.write(reinterpret_cast<const char *>(data.data()),
                       static_cast<std::streamsize>(data.size()));
      if (!impl_->ofs.good()) {
        return std::unexpected(
            Error{ErrorCategory::IoFailure, "Failed writing stored ZIP entry payload to archive"});
      }
    }
    compressed_bytes = static_cast<u64>(data.size());
  } else {
    z_stream zs{};
    const int init_rc =
        ::deflateInit2(&zs, Z_DEFAULT_COMPRESSION, Z_DEFLATED, -MAX_WBITS, 8, Z_DEFAULT_STRATEGY);
    if (init_rc != Z_OK) {
      return std::unexpected(Error{ErrorCategory::IoFailure, "zlib deflateInit2 failed"});
    }
    DeflateGuard guard{&zs};

    std::array<u8, kStreamChunkBytes> out_buf{};
    std::size_t in_offset = 0;
    int rc = Z_OK;

    do {
      if (zs.avail_in == 0 && in_offset < data.size()) {
        const std::size_t take = std::min(data.size() - in_offset, kStreamChunkBytes);
        zs.next_in = data.data() + in_offset;
        zs.avail_in = static_cast<uInt>(take);
        in_offset += take;
      }

      const int flush = (in_offset == data.size()) ? Z_FINISH : Z_NO_FLUSH;
      zs.next_out = out_buf.data();
      zs.avail_out = static_cast<uInt>(out_buf.size());

      rc = ::deflate(&zs, flush);
      if (rc != Z_OK && rc != Z_STREAM_END && rc != Z_BUF_ERROR) {
        return std::unexpected(
            Error{ErrorCategory::IoFailure, "zlib deflate failed with code " + std::to_string(rc)});
      }

      const std::size_t produced = out_buf.size() - static_cast<std::size_t>(zs.avail_out);
      if (produced > 0u) {
        const u64 prod_u64 = static_cast<u64>(produced);
        if (prod_u64 > kMaxU32 - compressed_bytes) {
          return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                       "Compressed ZIP entry exceeds 32-bit PKZIP size limit: '" +
                                           std::string(entry_path) + "'"});
        }
        impl_->ofs.write(reinterpret_cast<const char *>(out_buf.data()),
                         static_cast<std::streamsize>(produced));
        if (!impl_->ofs.good()) {
          return std::unexpected(Error{ErrorCategory::IoFailure,
                                       "Failed writing deflated ZIP entry payload to archive"});
        }
        compressed_bytes += prod_u64;
      }
    } while (rc != Z_STREAM_END);
  }

  const u64 end_offset = lfh_offset + header_bytes + compressed_bytes;
  return impl_->PatchAndRecord(std::string(entry_path), method, lfh_offset, end_offset, crc,
                               static_cast<u32>(compressed_bytes), uncompressed_bytes);
}

VoidResult ZipStreamWriter::Finish() {
  if (!impl_ || !impl_->active || impl_->finished || !impl_->ofs.is_open()) {
    return std::unexpected(
        Error{ErrorCategory::InvalidArgument, "ZipStreamWriter is not active or already finished"});
  }
  constexpr u64 kMaxU32 = static_cast<u64>(std::numeric_limits<u32>::max());
  if (impl_->current_offset > kMaxU32) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                 "ZIP central directory offset exceeds 32-bit PKZIP limit"});
  }
  const u32 cd_offset = static_cast<u32>(impl_->current_offset);

  u64 cd_bytes = 0;
  std::vector<u8> entry_buf;
  for (const WrittenEntry &we : impl_->cd_entries) {
    entry_buf.clear();
    entry_buf.reserve(46u + we.path.size());
    AppendU32(entry_buf, kCentralDirHeaderSig);
    AppendU16(entry_buf, 20u); /* version made by */
    AppendU16(entry_buf, 20u); /* version needed to extract */
    AppendU16(entry_buf, 0u);  /* general purpose bit flag */
    AppendU16(entry_buf, we.method);
    AppendU16(entry_buf, 0u); /* mod time */
    AppendU16(entry_buf, 0u); /* mod date */
    AppendU32(entry_buf, we.crc);
    AppendU32(entry_buf, we.compressed_size);
    AppendU32(entry_buf, we.uncompressed_size);
    AppendU16(entry_buf, static_cast<u16>(we.path.size()));
    AppendU16(entry_buf, 0u); /* extra field length */
    AppendU16(entry_buf, 0u); /* comment length */
    AppendU16(entry_buf, 0u); /* disk number start */
    AppendU16(entry_buf, 0u); /* internal file attributes */
    AppendU32(entry_buf, 0u); /* external file attributes */
    AppendU32(entry_buf, we.local_header_offset);
    entry_buf.insert(entry_buf.end(), we.path.begin(), we.path.end());

    if (static_cast<u64>(entry_buf.size()) > kMaxU32 - cd_bytes) {
      return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                   "ZIP central directory exceeds 32-bit PKZIP limit"});
    }
    impl_->ofs.write(reinterpret_cast<const char *>(entry_buf.data()),
                     static_cast<std::streamsize>(entry_buf.size()));
    cd_bytes += static_cast<u64>(entry_buf.size());
  }

  std::vector<u8> eocd;
  eocd.reserve(22u);
  AppendU32(eocd, kEndOfCentralDirSig);
  AppendU16(eocd, 0u); /* number of this disk */
  AppendU16(eocd, 0u); /* disk where central directory starts */
  AppendU16(eocd, static_cast<u16>(impl_->cd_entries.size()));
  AppendU16(eocd, static_cast<u16>(impl_->cd_entries.size()));
  AppendU32(eocd, static_cast<u32>(cd_bytes));
  AppendU32(eocd, cd_offset);
  AppendU16(eocd, 0u); /* comment length */

  impl_->ofs.write(reinterpret_cast<const char *>(eocd.data()),
                   static_cast<std::streamsize>(eocd.size()));
  impl_->ofs.close();
  std::error_code ec;
  if (impl_->ofs.good())
    std::filesystem::rename(impl_->TempPath(),
                            PathFromUtf8<std::filesystem::path>(impl_->output_path), ec);
  const bool ok = impl_->ofs.good() && !ec;
  if (ok)
    impl_->active = false;
  else
    impl_->Discard();
  impl_->finished = true;

  if (!ok) {
    return std::unexpected(
        Error{ErrorCategory::IoFailure, "Failed finalizing ZIP central directory and EOCD"});
  }
  return {};
}

ZipPack::ZipPack(ZipPack &&other) noexcept
    : path_(std::move(other.path_)), file_size_(other.file_size_), cd_offset_(other.cd_offset_),
      limits_(other.limits_), entries_(std::move(other.entries_)), index_(std::move(other.index_)),
      cached_data_offsets_(std::move(other.cached_data_offsets_)),
      native_handle_(std::exchange(other.native_handle_, kInvalidNativeHandle)),
      mapped_data_(std::exchange(other.mapped_data_, nullptr)),
      mapped_size_(std::exchange(other.mapped_size_, 0u)),
      mapping_handle_(std::exchange(other.mapping_handle_, kInvalidNativeHandle)),
      memory_buffer_(std::move(other.memory_buffer_)),
      is_memory_backed_(std::exchange(other.is_memory_backed_, false)) {}

ZipPack &ZipPack::operator=(ZipPack &&other) noexcept {
  if (this != &other) {
    Close();
    path_ = std::move(other.path_);
    file_size_ = other.file_size_;
    cd_offset_ = other.cd_offset_;
    limits_ = other.limits_;
    entries_ = std::move(other.entries_);
    index_ = std::move(other.index_);
    cached_data_offsets_ = std::move(other.cached_data_offsets_);
    native_handle_ = std::exchange(other.native_handle_, kInvalidNativeHandle);
    mapped_data_ = std::exchange(other.mapped_data_, nullptr);
    mapped_size_ = std::exchange(other.mapped_size_, 0u);
    mapping_handle_ = std::exchange(other.mapping_handle_, kInvalidNativeHandle);
    memory_buffer_ = std::move(other.memory_buffer_);
    is_memory_backed_ = std::exchange(other.is_memory_backed_, false);
  }
  return *this;
}

ZipPack::~ZipPack() { Close(); }

void ZipPack::Close() noexcept {
  if (mapped_data_ != nullptr || mapping_handle_ != kInvalidNativeHandle) {
    UnmapReadOnlyFile(mapped_data_, mapped_size_, mapping_handle_);
    mapped_data_ = nullptr;
    mapped_size_ = 0u;
    mapping_handle_ = kInvalidNativeHandle;
  }
  if (native_handle_ != kInvalidNativeHandle) {
    CloseReadOnlyHandle(native_handle_);
    native_handle_ = kInvalidNativeHandle;
  }
}

std::span<const u8> ZipPack::ArchiveSpan() const noexcept {
  if (is_memory_backed_) {
    return memory_buffer_;
  }
  if (mapped_data_ != nullptr) {
    return std::span<const u8>(mapped_data_, mapped_size_);
  }
  return {};
}

Result<u64> ZipPack::ResolveDataOffset(std::size_t entry_idx, const EntryRecord &rec) const {
  if (cached_data_offsets_ != nullptr && entry_idx < entries_.size()) {
    const u64 cached = cached_data_offsets_[entry_idx].load(std::memory_order_acquire);
    if (cached != kUncachedDataOffset) {
      return cached;
    }
  }

  const u64 lfh_offset = static_cast<u64>(rec.local_header_offset);
  if (lfh_offset > cd_offset_ || cd_offset_ - lfh_offset < 30ull || lfh_offset > file_size_ ||
      file_size_ - lfh_offset < 30ull) {
    return std::unexpected(Error{ErrorCategory::ParseFailure,
                                 "Corrupt ZIP local header bounds for '" + rec.path + "'"});
  }

  std::array<u8, 30> lfh{};
  const std::span<const u8> archive = ArchiveSpan();
  const bool use_span = !archive.empty();
  if (!ReadSourceAt(use_span, archive, native_handle_, path_, lfh_offset, lfh.data(), lfh.size())) {
    return std::unexpected(Error{ErrorCategory::IoFailure,
                                 "Failed to read ZIP local file header for '" + rec.path + "'"});
  }

  if (ReadU32(lfh, 0u) != kLocalFileHeaderSig) {
    return std::unexpected(Error{ErrorCategory::ParseFailure,
                                 "Invalid ZIP local file header signature for '" + rec.path + "'"});
  }

  const u16 lfh_flags = ReadU16(lfh, 6u);
  const u16 lfh_method = ReadU16(lfh, 8u);
  const u32 lfh_crc = ReadU32(lfh, 14u);
  const u32 lfh_comp_size = ReadU32(lfh, 18u);
  const u32 lfh_uncomp_size = ReadU32(lfh, 22u);
  const u16 lfh_name_len = ReadU16(lfh, 26u);
  const u16 lfh_extra_len = ReadU16(lfh, 28u);

  if ((lfh_flags & 0x0001u) != 0u) {
    return std::unexpected(Error{ErrorCategory::UnsupportedFormat,
                                 "Encrypted ZIP local file header for '" + rec.path + "'"});
  }
  if (lfh_method != rec.compression_method) {
    return std::unexpected(
        Error{ErrorCategory::ParseFailure,
              "ZIP local file header compression method mismatch for '" + rec.path + "'"});
  }
  if ((lfh_flags & 0x0008u) == 0u) {
    if (lfh_crc != rec.crc32 || lfh_comp_size != rec.compressed_size ||
        lfh_uncomp_size != rec.uncompressed_size) {
      return std::unexpected(
          Error{ErrorCategory::ParseFailure,
                "ZIP local file header metadata mismatch for '" + rec.path + "'"});
    }
  }
  if (static_cast<std::size_t>(lfh_name_len) != rec.path.size()) {
    return std::unexpected(
        Error{ErrorCategory::ParseFailure,
              "ZIP local file header name length mismatch for '" + rec.path + "'"});
  }

  const u64 data_offset =
      lfh_offset + 30ull + static_cast<u64>(lfh_name_len) + static_cast<u64>(lfh_extra_len);
  if (data_offset > cd_offset_ ||
      static_cast<u64>(rec.compressed_size) > cd_offset_ - data_offset ||
      data_offset > file_size_ ||
      static_cast<u64>(rec.compressed_size) > file_size_ - data_offset) {
    return std::unexpected(
        Error{ErrorCategory::ParseFailure,
              "Corrupt ZIP entry payload bounds exceed archive central directory for '" + rec.path +
                  "'"});
  }

  std::string lfh_name(static_cast<std::size_t>(lfh_name_len), '\0');
  if (lfh_name_len > 0u &&
      !ReadSourceAt(use_span, archive, native_handle_, path_, lfh_offset + 30ull,
                    reinterpret_cast<u8 *>(lfh_name.data()), lfh_name.size())) {
    return std::unexpected(
        Error{ErrorCategory::IoFailure,
              "Failed to read ZIP local file header name for '" + rec.path + "'"});
  }
  if (lfh_name != rec.path) {
    return std::unexpected(Error{ErrorCategory::ParseFailure,
                                 "ZIP local file header filename mismatch for '" + rec.path + "'"});
  }

  if (cached_data_offsets_ != nullptr && entry_idx < entries_.size()) {
    cached_data_offsets_[entry_idx].store(data_offset, std::memory_order_release);
  }
  return data_offset;
}

VoidResult WriteZipArchive(std::string_view output_path_sv,
                           std::span<const ZipEntryInput> entries) {
  if (entries.size() > std::numeric_limits<u16>::max()) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                 "ZIP archive exceeds maximum 65535 entries for standard PKZIP"});
  }

  ZipStreamWriter writer;
  VoidResult begin_rc = writer.Begin(output_path_sv);
  if (!begin_rc) {
    return begin_rc;
  }

  for (const ZipEntryInput &entry : entries) {
    VoidResult add_rc = writer.AddBytes(entry.path, entry.data, entry.align_4k, entry.compress);
    if (!add_rc) {
      return add_rc;
    }
  }

  return writer.Finish();
}

struct ZipEocdInfo {
  u64 eocd_offset = 0;
  u16 total_entries = 0;
  u32 cd_size = 0;
  u32 cd_offset = 0;
};

[[nodiscard]] Result<ZipEocdInfo> ParseZipEocd(std::span<const u8> tail_buf, u64 tail_offset,
                                               u64 file_size, const ZipLimits &limits,
                                               const char *bounds_label) {
  bool found_eocd = false;
  std::size_t eocd_pos = 0;
  for (std::size_t pos = tail_buf.size() - 22u;; --pos) {
    if (ReadU32(tail_buf, pos) == kEndOfCentralDirSig) {
      const u16 comment_len = ReadU16(tail_buf, pos + 20u);
      if (pos + 22u + static_cast<std::size_t>(comment_len) == tail_buf.size()) {
        found_eocd = true;
        eocd_pos = pos;
        break;
      }
    }
    if (pos == 0u)
      break;
  }
  if (!found_eocd) {
    return std::unexpected(Error{ErrorCategory::ParseFailure,
                                 "Invalid ZIP archive: End of Central Directory record not found"});
  }

  const u64 eocd_offset = tail_offset + static_cast<u64>(eocd_pos);
  const u16 disk_num = ReadU16(tail_buf, eocd_pos + 4u);
  const u16 cd_disk = ReadU16(tail_buf, eocd_pos + 6u);
  const u16 disk_entries = ReadU16(tail_buf, eocd_pos + 8u);
  const u16 total_entries = ReadU16(tail_buf, eocd_pos + 10u);
  const u32 cd_size = ReadU32(tail_buf, eocd_pos + 12u);
  const u32 cd_offset = ReadU32(tail_buf, eocd_pos + 16u);
  if (disk_num != 0u || cd_disk != 0u || disk_entries != total_entries) {
    return std::unexpected(
        Error{ErrorCategory::UnsupportedFormat, "Multi-disk ZIP archives are not supported"});
  }
  if (static_cast<u32>(total_entries) > limits.max_entries) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                 "ZIP archive entry count exceeds configured max_entries limit"});
  }
  if (static_cast<u64>(cd_offset) > file_size ||
      static_cast<u64>(cd_size) > file_size - static_cast<u64>(cd_offset) ||
      static_cast<u64>(cd_offset) + static_cast<u64>(cd_size) > eocd_offset) {
    return std::unexpected(
        Error{ErrorCategory::ParseFailure,
              std::string("Corrupt ZIP archive: central directory bounds exceed ") + bounds_label});
  }
  if (static_cast<u64>(cd_size) > kMaxCentralDirBytes) {
    return std::unexpected(
        Error{ErrorCategory::InvalidArgument, "ZIP central directory exceeds maximum safe size"});
  }
  if (static_cast<u64>(total_entries) * 46ull > static_cast<u64>(cd_size)) {
    return std::unexpected(
        Error{ErrorCategory::ParseFailure,
              "Corrupt ZIP archive: entry count exceeds central directory size"});
  }
  return ZipEocdInfo{eocd_offset, total_entries, cd_size, cd_offset};
}

VoidResult ZipPack::ParseCentralDirectory(std::span<const u8> cd_buf, u64 cd_offset,
                                          u16 total_entries, u64 file_size,
                                          const ZipLimits &limits) {
  cd_offset_ = cd_offset;
  entries_.reserve(total_entries);
  index_.reserve(total_entries);
  u64 total_uncompressed_bytes = 0;
  std::size_t pos = 0;
  for (u16 i = 0; i < total_entries; ++i) {
    if (cd_buf.size() - pos < 46u) {
      return std::unexpected(
          Error{ErrorCategory::ParseFailure,
                "Truncated ZIP central directory header at entry " + std::to_string(i)});
    }
    if (ReadU32(cd_buf, pos) != kCentralDirHeaderSig) {
      return std::unexpected(
          Error{ErrorCategory::ParseFailure,
                "Invalid ZIP central directory signature at entry " + std::to_string(i)});
    }
    const u16 flags = ReadU16(cd_buf, pos + 8u);
    const u16 method = ReadU16(cd_buf, pos + 10u);
    const u32 crc = ReadU32(cd_buf, pos + 16u);
    const u32 compressed_size = ReadU32(cd_buf, pos + 20u);
    const u32 uncompressed_size = ReadU32(cd_buf, pos + 24u);
    const u16 name_len = ReadU16(cd_buf, pos + 28u);
    const u16 extra_len = ReadU16(cd_buf, pos + 30u);
    const u16 comment_len = ReadU16(cd_buf, pos + 32u);
    const u32 external_attrs = ReadU32(cd_buf, pos + 38u);
    const u32 local_offset = ReadU32(cd_buf, pos + 42u);
    pos += 46u;
    const std::size_t variable_len = static_cast<std::size_t>(name_len) +
                                     static_cast<std::size_t>(extra_len) +
                                     static_cast<std::size_t>(comment_len);
    if (cd_buf.size() - pos < variable_len) {
      return std::unexpected(
          Error{ErrorCategory::ParseFailure,
                "Truncated ZIP central directory variable fields at entry " + std::to_string(i)});
    }
    std::string entry_path(reinterpret_cast<const char *>(cd_buf.data() + pos),
                           static_cast<std::size_t>(name_len));
    pos += variable_len;
    if (auto path_ok = ValidateZipEntryPath(entry_path, /*allow_trailing_slash=*/true); !path_ok)
      return path_ok;
    if (((external_attrs >> 16u) & kUnixModeTypeMask) == kUnixModeSymlink) {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument,
                "ZIP archive contains disallowed Unix symlink entry: '" + entry_path + "'"});
    }
    if ((flags & 0x0001u) != 0u) {
      return std::unexpected(
          Error{ErrorCategory::UnsupportedFormat,
                "Encrypted ZIP entries are not supported: '" + entry_path + "'"});
    }
    if (method != kMethodStore && method != kMethodDeflate) {
      return std::unexpected(Error{ErrorCategory::UnsupportedFormat,
                                   "Unsupported ZIP compression method " + std::to_string(method) +
                                       " for entry '" + entry_path + "'"});
    }
    if (static_cast<u64>(local_offset) > cd_offset || cd_offset - local_offset < 30ull) {
      return std::unexpected(
          Error{ErrorCategory::ParseFailure,
                "Corrupt ZIP local header offset for entry '" + entry_path + "'"});
    }
    if (static_cast<u64>(compressed_size) > file_size) {
      return std::unexpected(
          Error{ErrorCategory::ParseFailure,
                "Corrupt ZIP compressed size exceeds archive size for entry '" + entry_path + "'"});
    }
    if (static_cast<u64>(uncompressed_size) >
        limits.max_total_uncompressed_bytes - total_uncompressed_bytes) {
      return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                   "ZIP archive cumulative uncompressed size exceeds "
                                   "max_total_uncompressed_bytes limit"});
    }
    total_uncompressed_bytes += static_cast<u64>(uncompressed_size);
    if (!entry_path.empty() && entry_path.back() == '/') {
      if (uncompressed_size != 0u || compressed_size != 0u) {
        return std::unexpected(
            Error{ErrorCategory::ParseFailure,
                  "ZIP directory entry has non-zero payload: '" + entry_path + "'"});
      }
      continue;
    }
    if (index_.find(entry_path) != index_.end()) {
      return std::unexpected(Error{ErrorCategory::ParseFailure,
                                   "Duplicate entry path in ZIP archive: '" + entry_path + "'"});
    }
    const std::size_t idx = entries_.size();
    index_.emplace(entry_path, idx);
    entries_.push_back(EntryRecord{
        .path = std::move(entry_path),
        .compression_method = method,
        .crc32 = crc,
        .compressed_size = compressed_size,
        .uncompressed_size = uncompressed_size,
        .local_header_offset = local_offset,
    });
  }
  return {};
}

Result<ZipPack> ZipPack::Open(std::string_view path_sv, ZipLimits limits) {
  const auto path = PathFromUtf8<std::filesystem::path>(path_sv);
  const std::string path_str(path_sv);
  const OpenedHandle opened = OpenReadOnlyHandle(path);
  NativeHandleGuard handle_guard{opened.handle};
  if (handle_guard.handle == kInvalidNativeHandle) {
    if (opened.not_found) {
      return std::unexpected(
          Error{ErrorCategory::FileNotFound, "ZIP archive not found: '" + path_str + "'"});
    }
    return std::unexpected(
        Error{ErrorCategory::IoFailure, "Failed to open ZIP archive: '" + path_str + "'"});
  }
  MOSAIC_TRY_ASSIGN(const u64 file_size, QueryRegularFileSize(handle_guard.handle, path_sv));
  if (file_size < 22ull) {
    return std::unexpected(
        Error{ErrorCategory::ParseFailure, "ZIP archive is truncated (smaller than 22-byte EOCD)"});
  }
  const u64 tail_size = std::min<u64>(file_size, 22ull + 65535ull);
  const u64 tail_offset = file_size - tail_size;
  std::vector<u8> tail_buf(static_cast<std::size_t>(tail_size));
  if (!ReadAtExact(handle_guard.handle, path_str, tail_offset, tail_buf.data(), tail_buf.size())) {
    return std::unexpected(
        Error{ErrorCategory::IoFailure, "Failed to read ZIP End of Central Directory"});
  }
  MOSAIC_TRY_ASSIGN(const ZipEocdInfo eocd,
                    ParseZipEocd(tail_buf, tail_offset, file_size, limits, "file/EOCD"));
  std::vector<u8> cd_buf(static_cast<std::size_t>(eocd.cd_size));
  if (eocd.cd_size > 0u &&
      !ReadAtExact(handle_guard.handle, path_str, static_cast<u64>(eocd.cd_offset), cd_buf.data(),
                   cd_buf.size())) {
    return std::unexpected(Error{ErrorCategory::IoFailure, "Failed to read ZIP central directory"});
  }
  ZipPack pack;
  pack.path_ = path_str;
  pack.native_handle_ = handle_guard.Release();
  pack.file_size_ = file_size;
  pack.limits_ = limits;
  MOSAIC_TRY(pack.ParseCentralDirectory(cd_buf, static_cast<u64>(eocd.cd_offset),
                                        eocd.total_entries, file_size, limits));
  if (!pack.entries_.empty()) {
    pack.cached_data_offsets_ = std::make_unique<std::atomic<u64>[]>(pack.entries_.size());
    for (std::size_t i = 0u; i < pack.entries_.size(); ++i)
      pack.cached_data_offsets_[i].store(kUncachedDataOffset, std::memory_order_relaxed);
  }
  return pack;
}

Result<ZipPack> ZipPack::OpenMemory(std::span<const u8> bytes, const ZipOpenOptions &opts) {
  const u64 file_size = static_cast<u64>(bytes.size());
  if (file_size < 22ull) {
    return std::unexpected(
        Error{ErrorCategory::ParseFailure, "ZIP archive is truncated (smaller than 22-byte EOCD)"});
  }
  const u64 tail_size = std::min<u64>(file_size, 22ull + 65535ull);
  const u64 tail_offset = file_size - tail_size;
  const std::span<const u8> tail_buf =
      bytes.subspan(static_cast<std::size_t>(tail_offset), static_cast<std::size_t>(tail_size));
  MOSAIC_TRY_ASSIGN(const ZipEocdInfo eocd,
                    ParseZipEocd(tail_buf, tail_offset, file_size, opts, "buffer/EOCD"));
  const std::span<const u8> cd_buf = bytes.subspan(static_cast<std::size_t>(eocd.cd_offset),
                                                   static_cast<std::size_t>(eocd.cd_size));
  ZipPack pack;
  pack.file_size_ = file_size;
  pack.limits_ = opts;
  pack.is_memory_backed_ = true;
  MOSAIC_TRY(pack.ParseCentralDirectory(cd_buf, static_cast<u64>(eocd.cd_offset),
                                        eocd.total_entries, file_size, opts));
  if (!pack.entries_.empty()) {
    pack.cached_data_offsets_ = std::make_unique<std::atomic<u64>[]>(pack.entries_.size());
    for (std::size_t i = 0u; i < pack.entries_.size(); ++i)
      pack.cached_data_offsets_[i].store(kUncachedDataOffset, std::memory_order_relaxed);
  }
  pack.memory_buffer_.assign(bytes.begin(), bytes.end());
  return pack;
}

bool ZipPack::Contains(std::string_view virtual_path) const noexcept {
  return index_.find(virtual_path) != index_.end();
}

std::vector<std::string> ZipPack::ListEntries() const {
  std::vector<std::string> result;
  result.reserve(entries_.size());
  for (const EntryRecord &rec : entries_) {
    result.push_back(rec.path);
  }
  std::sort(result.begin(), result.end());
  return result;
}

Result<std::span<const u8>> ZipPack::ViewEntrySpan(std::string_view virtual_path) const {
  const std::span<const u8> archive = ArchiveSpan();
  if (archive.empty()) {
    return std::unexpected(
        Error{ErrorCategory::UnsupportedFormat,
              "Zero-copy span view requires memory-mapped or memory-backed ZIP"});
  }

  const auto it = index_.find(virtual_path);
  if (it == index_.end()) {
    return std::unexpected(Error{ErrorCategory::FileNotFound, "Entry not found in ZIP archive: '" +
                                                                  std::string(virtual_path) + "'"});
  }

  const std::size_t entry_idx = it->second;
  const EntryRecord &rec = entries_[entry_idx];

  if (rec.compression_method != kMethodStore) {
    return std::unexpected(
        Error{ErrorCategory::UnsupportedFormat,
              "Zero-copy span view is only available for Store ZIP entries: '" + rec.path + "'"});
  }
  if (static_cast<u64>(rec.uncompressed_size) > limits_.max_entry_uncompressed_bytes) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                 "ZIP entry '" + rec.path +
                                     "' uncompressed size exceeds max_entry_uncompressed_bytes"});
  }
  if (rec.compressed_size != rec.uncompressed_size) {
    return std::unexpected(
        Error{ErrorCategory::ParseFailure,
              "Corrupt Store ZIP entry '" + rec.path + "': compressed size != uncompressed size"});
  }

  const Result<u64> offset_res = ResolveDataOffset(entry_idx, rec);
  if (!offset_res) {
    return std::unexpected(offset_res.error());
  }
  const u64 data_offset = *offset_res;
  if (data_offset > archive.size() ||
      static_cast<u64>(rec.compressed_size) > archive.size() - data_offset) {
    return std::unexpected(
        Error{ErrorCategory::ParseFailure,
              "Corrupt ZIP entry payload bounds exceed archive size for '" + rec.path + "'"});
  }

  const std::span<const u8> view = archive.subspan(static_cast<std::size_t>(data_offset),
                                                   static_cast<std::size_t>(rec.compressed_size));
  if (ComputeCrc32(view) != rec.crc32) {
    return std::unexpected(
        Error{ErrorCategory::ParseFailure, "CRC-32 mismatch for ZIP entry '" + rec.path + "'"});
  }
  return view;
}

Result<ZipPack::StoredEntryRange> ZipPack::LocateStoredEntry(std::string_view virtual_path) const {
  const auto it = index_.find(virtual_path);
  if (it == index_.end()) {
    return std::unexpected(Error{ErrorCategory::FileNotFound, "Entry not found in ZIP archive: '" +
                                                                  std::string(virtual_path) + "'"});
  }

  const std::size_t entry_idx = it->second;
  const EntryRecord &rec = entries_[entry_idx];
  if (rec.compression_method != kMethodStore) {
    return std::unexpected(Error{
        ErrorCategory::UnsupportedFormat,
        "Direct range streaming is only available for Store ZIP entries: '" + rec.path + "'"});
  }
  if (static_cast<u64>(rec.uncompressed_size) > limits_.max_entry_uncompressed_bytes) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                 "ZIP entry '" + rec.path +
                                     "' uncompressed size exceeds max_entry_uncompressed_bytes"});
  }
  if (rec.compressed_size != rec.uncompressed_size) {
    return std::unexpected(
        Error{ErrorCategory::ParseFailure,
              "Corrupt Store ZIP entry '" + rec.path + "': compressed size != uncompressed size"});
  }

  MOSAIC_TRY_ASSIGN(const u64 data_offset, ResolveDataOffset(entry_idx, rec));
  return StoredEntryRange{data_offset, static_cast<u64>(rec.uncompressed_size)};
}

VoidResult ZipPack::ReadRawRange(u64 archive_offset, std::span<u8> dst) const {
  if (dst.empty()) {
    return {};
  }
  if (archive_offset > file_size_ || static_cast<u64>(dst.size()) > file_size_ - archive_offset) {
    return std::unexpected(
        Error{ErrorCategory::IoFailure, "ZIP range read exceeds archive bounds"});
  }
  const std::span<const u8> archive = ArchiveSpan();
  const bool use_span = !archive.empty();
  if (!ReadSourceAt(use_span, archive, native_handle_, path_, archive_offset, dst.data(),
                    dst.size())) {
    return std::unexpected(
        Error{ErrorCategory::IoFailure, "Failed to read range from ZIP archive"});
  }
  return {};
}

Result<std::vector<u8>> ZipPack::ReadEntry(std::string_view virtual_path) const {
  const auto it = index_.find(virtual_path);
  if (it == index_.end()) {
    return std::unexpected(Error{ErrorCategory::FileNotFound, "Entry not found in ZIP archive: '" +
                                                                  std::string(virtual_path) + "'"});
  }

  const std::size_t entry_idx = it->second;
  const EntryRecord &rec = entries_[entry_idx];

  if (static_cast<u64>(rec.uncompressed_size) > limits_.max_entry_uncompressed_bytes) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                 "ZIP entry '" + rec.path +
                                     "' uncompressed size exceeds max_entry_uncompressed_bytes"});
  }

  if (rec.compression_method == kMethodStore) {
    if (rec.compressed_size != rec.uncompressed_size) {
      return std::unexpected(
          Error{ErrorCategory::ParseFailure, "Corrupt Store ZIP entry '" + rec.path +
                                                 "': compressed size != uncompressed size"});
    }
  } else if (rec.compression_method == kMethodDeflate) {
    if (rec.compressed_size == 0u && rec.uncompressed_size > 0u) {
      return std::unexpected(Error{
          ErrorCategory::InvalidArgument,
          "ZIP entry '" + rec.path + "' has zero compressed size with non-zero uncompressed size"});
    }
    if (rec.compressed_size > 0u &&
        (static_cast<u64>(rec.uncompressed_size) / static_cast<u64>(rec.compressed_size)) >
            static_cast<u64>(limits_.max_compression_ratio)) {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument,
                "ZIP entry '" + rec.path + "' exceeds max_compression_ratio (potential zip bomb)"});
    }
  } else {
    return std::unexpected(Error{ErrorCategory::UnsupportedFormat,
                                 "Unsupported ZIP compression method for '" + rec.path + "'"});
  }

  const Result<u64> offset_res = ResolveDataOffset(entry_idx, rec);
  if (!offset_res) {
    return std::unexpected(offset_res.error());
  }
  const u64 data_offset = *offset_res;

  /* Zero-copy span path when archive is memory-mapped or memory-backed. */
  const std::span<const u8> archive = ArchiveSpan();
  if (!archive.empty()) {
    if (data_offset > archive.size() ||
        static_cast<u64>(rec.compressed_size) > archive.size() - data_offset) {
      return std::unexpected(
          Error{ErrorCategory::ParseFailure,
                "Corrupt ZIP entry payload bounds exceed archive size for '" + rec.path + "'"});
    }
    const std::span<const u8> payload_span = archive.subspan(
        static_cast<std::size_t>(data_offset), static_cast<std::size_t>(rec.compressed_size));
    if (rec.compression_method == kMethodStore) {
      if (ComputeCrc32(payload_span) != rec.crc32) {
        return std::unexpected(
            Error{ErrorCategory::ParseFailure, "CRC-32 mismatch for ZIP entry '" + rec.path + "'"});
      }
      return std::vector<u8>(payload_span.begin(), payload_span.end());
    }
    return InflateRawAndVerifyCrc(payload_span, rec.uncompressed_size,
                                  limits_.max_entry_uncompressed_bytes, rec.crc32, rec.path);
  }

  std::vector<u8> raw_payload(static_cast<std::size_t>(rec.compressed_size));
  if (rec.compressed_size > 0u) {
    if (!ReadAtExact(native_handle_, path_, data_offset, raw_payload.data(), raw_payload.size())) {
      return std::unexpected(Error{ErrorCategory::IoFailure,
                                   "Failed to read ZIP entry payload for '" + rec.path + "'"});
    }
  }

  if (rec.compression_method == kMethodStore) {
    if (ComputeCrc32(raw_payload) != rec.crc32) {
      return std::unexpected(
          Error{ErrorCategory::ParseFailure, "CRC-32 mismatch for ZIP entry '" + rec.path + "'"});
    }
    return raw_payload;
  }

  return InflateRawAndVerifyCrc(raw_payload, rec.uncompressed_size,
                                limits_.max_entry_uncompressed_bytes, rec.crc32, rec.path);
}

} /* namespace mosaic */
