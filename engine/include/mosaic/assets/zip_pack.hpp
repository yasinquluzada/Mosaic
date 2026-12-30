#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <mosaic/base/defines.hpp>
#include <mosaic/base/error.hpp>
#include <mosaic/base/hash.hpp>

namespace mosaic {

/// align_4k pads the local header so the entry's data starts on a 4 KiB boundary.
struct ZipEntryInput {
  std::string path;
  std::vector<u8> data;
  bool compress = true;
  bool align_4k = false;
};

/// Writes a PKZIP archive (Store or Deflate, CRC-32; no Zip64), replacing any existing file. File
/// system paths in this header are UTF-8.
[[nodiscard]] MOSAIC_ASSETS_API VoidResult WriteZipArchive(std::string_view output_path,
                                                           std::span<const ZipEntryInput> entries);

/// Writes a PKZIP archive entry by entry without holding it in memory. The archive is built in
/// `<output_path>.tmp` and replaces the output only on a successful Finish. Not thread-safe.
class ZipStreamWriter {
public:
  MOSAIC_ASSETS_API ZipStreamWriter();
  ZipStreamWriter(const ZipStreamWriter &) = delete;
  ZipStreamWriter &operator=(const ZipStreamWriter &) = delete;
  MOSAIC_ASSETS_API ZipStreamWriter(ZipStreamWriter &&other) noexcept;
  MOSAIC_ASSETS_API ZipStreamWriter &operator=(ZipStreamWriter &&other) noexcept;
  MOSAIC_ASSETS_API ~ZipStreamWriter();

  /// Starts an archive for `output_path`, abandoning any in progress.
  [[nodiscard]] MOSAIC_ASSETS_API VoidResult Begin(std::string_view output_path);

  /// Appends a file from disk. Rejects unsafe or duplicate entry paths and anything past the 4 GiB
  /// or 65535-entry PKZIP limits with InvalidArgument.
  [[nodiscard]] MOSAIC_ASSETS_API VoidResult AddFileFromDisk(std::string_view entry_path,
                                                             std::string_view disk_path,
                                                             bool align_4k = false,
                                                             bool compress = true);

  /// AddFileFromDisk for data already in memory.
  [[nodiscard]] MOSAIC_ASSETS_API VoidResult AddBytes(std::string_view entry_path,
                                                      std::span<const u8> data,
                                                      bool align_4k = false, bool compress = true);

  /// Writes the central directory. The writer must be restarted with Begin before further use.
  [[nodiscard]] MOSAIC_ASSETS_API VoidResult Finish();

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Defences against hostile archives. Entry count and total size are checked at open; per-entry
/// size and compression ratio when an entry is read.
struct ZipLimits {
  u64 max_entry_uncompressed_bytes = 256ull * 1024ull * 1024ull;
  u32 max_compression_ratio = 100u;
  u32 max_entries = 65536u;
  u64 max_total_uncompressed_bytes = 512ull * 1024ull * 1024ull;
};

using ZipOpenOptions = ZipLimits;

/// Read-only zip archive. Const members are safe to call concurrently; Close, moves and destruction
/// are not.
class ZipPack {
public:
  ZipPack() = default;
  ZipPack(const ZipPack &) = delete;
  ZipPack &operator=(const ZipPack &) = delete;
  MOSAIC_ASSETS_API ZipPack(ZipPack &&other) noexcept;
  MOSAIC_ASSETS_API ZipPack &operator=(ZipPack &&other) noexcept;
  MOSAIC_ASSETS_API ~ZipPack();

  /// Releases the OS handle and mapping. Idempotent.
  MOSAIC_ASSETS_API void Close() noexcept;

  /// Validates the central directory before anything is allocated from its counts. Rejects
  /// traversal, absolute, drive-letter or NUL-bearing paths, duplicate entries and Unix symlinks.
  /// Encrypted, multi-disk and other than Store or Deflate archives fail with UnsupportedFormat.
  [[nodiscard]] MOSAIC_ASSETS_API static Result<ZipPack> Open(std::string_view path,
                                                              ZipLimits limits = {});

  /// Open over bytes already in memory, with no disk I/O.
  [[nodiscard]] MOSAIC_ASSETS_API static Result<ZipPack>
  OpenMemory(std::span<const u8> bytes, const ZipOpenOptions &opts = {});

  /// Exact match against the entry path; directory entries are not listed.
  [[nodiscard]] MOSAIC_ASSETS_API bool Contains(std::string_view virtual_path) const noexcept;
  [[nodiscard]] MOSAIC_ASSETS_API std::vector<std::string> ListEntries() const;

  /// Returns the entry inflated, after enforcing the limits and verifying CRC-32. FileNotFound for
  /// an unknown entry.
  [[nodiscard]] MOSAIC_ASSETS_API Result<std::vector<u8>>
  ReadEntry(std::string_view virtual_path) const;

  /// Zero-copy view of a stored entry, CRC-checked; valid while the pack is open. UnsupportedFormat
  /// if the entry is compressed or the archive is neither mapped nor in memory.
  [[nodiscard]] MOSAIC_ASSETS_API Result<std::span<const u8>>
  ViewEntrySpan(std::string_view virtual_path) const;

  struct StoredEntryRange {
    u64 data_offset = 0;
    u64 size = 0;
  };

  /// Locates a stored (uncompressed) entry's payload range after validating its local file header.
  /// UnsupportedFormat if the entry is compressed.
  [[nodiscard]] MOSAIC_ASSETS_API Result<StoredEntryRange>
  LocateStoredEntry(std::string_view virtual_path) const;

  /// Positional read from the underlying archive at `archive_offset` using thread-safe
  /// pread/ReadFile.
  [[nodiscard]] MOSAIC_ASSETS_API VoidResult ReadRawRange(u64 archive_offset,
                                                          std::span<u8> dst) const;

private:
  struct EntryRecord {
    std::string path;
    u16 compression_method = 0;
    u32 crc32 = 0;
    u32 compressed_size = 0;
    u32 uncompressed_size = 0;
    u32 local_header_offset = 0;
  };

  [[nodiscard]] std::span<const u8> ArchiveSpan() const noexcept;
  [[nodiscard]] Result<u64> ResolveDataOffset(std::size_t entry_idx, const EntryRecord &rec) const;
  [[nodiscard]] VoidResult ParseCentralDirectory(std::span<const u8> cd_buf, u64 cd_offset,
                                                 u16 total_entries, u64 file_size,
                                                 const ZipLimits &limits);

  std::string path_;
  u64 file_size_ = 0;
  u64 cd_offset_ = 0;
  ZipLimits limits_{};
  std::vector<EntryRecord> entries_;
  base::StringMap<std::size_t> index_;
  // Per-entry cached payload data offset (UINT64_MAX = uncached), populated
  // atomically on first read so local file headers are never re-read.
  std::unique_ptr<std::atomic<u64>[]> cached_data_offsets_;
  // Opaque persistent OS read-only handle (POSIX fd or Win32 HANDLE); -1 when
  // closed or memory-backed.
  std::intptr_t native_handle_ = -1;
  // Optional read-only memory mapping for file-backed archives.
  const u8 *mapped_data_ = nullptr;
  std::size_t mapped_size_ = 0u;
  std::intptr_t mapping_handle_ = -1;
  std::vector<u8> memory_buffer_;
  bool is_memory_backed_ = false;
};

} // namespace mosaic
