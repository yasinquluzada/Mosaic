#pragma once

#include <cstdint>
#include <iosfwd>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <mosaic/assets/pack_manifest.hpp>
#include <mosaic/assets/zip_pack.hpp>
#include <mosaic/base/defines.hpp>
#include <mosaic/base/error.hpp>
#include <mosaic/base/json.hpp>
#include <mosaic/modules/semver.hpp>

namespace mosaic {

/// Which mount satisfied a read. virtual_path is the normalized form of the requested path.
struct AssetAttribution {
  std::string pack_id;
  std::string virtual_path;
};

/// Composed document plus the ids of the packs that contributed to the root file, lowest priority
/// first. Packs that only supplied `$mixins` targets are not listed.
struct PatchedJsonResult {
  JsonValue value;
  std::vector<std::string> applied_packs;
};

/// Random-access view of one asset for chunked reads. Loose files and stored zip entries are read
/// from disk or the mapping on demand; a deflated or unmapped zip entry is held inflated in memory.
/// Keeps its zip pack alive, so it outlives a remount. Not thread-safe: one reader per consumer.
class MOSAIC_ASSETS_API AssetReader {
public:
  AssetReader(AssetReader &&) noexcept;
  AssetReader &operator=(AssetReader &&) noexcept;
  ~AssetReader();

  /// Bytes, fixed when the reader was opened.
  [[nodiscard]] u64 Size() const noexcept { return size_; }
  /// True when the whole asset had to be loaded to serve reads.
  [[nodiscard]] bool IsBuffered() const noexcept { return !owned_.empty(); }
  /// Copies up to dst.size() bytes starting at `offset` and returns the count, zero at or past the
  /// end. Fails with IoFailure if a loose file is now shorter than Size().
  [[nodiscard]] Result<std::size_t> ReadAt(u64 offset, std::span<u8> dst);

private:
  friend class Assets;
  AssetReader();

  u64 size_ = 0;
  u64 zip_entry_offset_ = 0;
  bool zip_streamed_ = false;
  std::intptr_t native_fd_ = -1;
  std::unique_ptr<std::ifstream> file_;
  std::shared_ptr<const ZipPack> zip_;
  std::span<const u8> view_;
  std::vector<u8> owned_;
};

/// Instance-owned virtual file system over mounted directories and zip packs. Virtual paths use
/// '/', are case-sensitive as far as the backing store is, and may not traverse or follow a symlink
/// out of their mount. Mounts are searched by descending priority, later mounts first among equals.
///
/// Thread-safe for concurrent reads and mount changes, except the move operations, which require
/// that no other thread still uses the source.
class Assets {
public:
  Assets() = default;
  Assets(const Assets &) = delete;
  Assets &operator=(const Assets &) = delete;
  MOSAIC_ASSETS_API Assets(Assets &&other) noexcept;
  MOSAIC_ASSETS_API Assets &operator=(Assets &&other) noexcept;
  ~Assets() = default;

  /// Mounts a directory under `mount_prefix` without reading a pack.json. File system paths passed
  /// to the Mount functions are UTF-8, except `argv0` of MountEngineDefaults, which is taken as
  /// main() received it. Fails on an empty or
  /// already mounted `pack_id` (InvalidArgument) or a missing directory (FileNotFound).
  [[nodiscard]] MOSAIC_ASSETS_API VoidResult MountDirectory(std::string pack_id,
                                                            std::string_view root_dir,
                                                            i32 priority = 0,
                                                            std::string mount_prefix = {});

  /// MountDirectory for a zip archive; `limits` are enforced at open and on every later read.
  [[nodiscard]] MOSAIC_ASSETS_API VoidResult MountZip(std::string pack_id,
                                                      std::string_view zip_path, i32 priority = 0,
                                                      std::string mount_prefix = {},
                                                      ZipLimits limits = {});

  /// MountZip for an archive already in memory, with no disk I/O.
  [[nodiscard]] MOSAIC_ASSETS_API VoidResult MountZipMemory(std::string pack_id,
                                                            std::span<const u8> bytes,
                                                            i32 priority = 0,
                                                            std::string mount_prefix = {},
                                                            ZipLimits limits = {});

  /// Mounts a directory or .zip that has a pack.json, taking the id, priority (load_order) and
  /// prefix from the manifest. Fails with InvalidArgument if `host_api` is outside the manifest's
  /// range or the id is already mounted. Declared dependencies and conflicts are not checked; use
  /// MountPackSet for that.
  [[nodiscard]] MOSAIC_ASSETS_API Result<PackManifest>
  MountPack(std::string_view dir_or_zip, SemVer host_api = kHostApiVersion, ZipLimits limits = {});

  /// Resolves all manifests with ResolvePackOrder and mounts the set atomically: on any error
  /// nothing is mounted. A pack never ranks below one ordered before it, so dependents override
  /// their dependencies whatever their load_order. Returns the manifests in mount order.
  [[nodiscard]] MOSAIC_ASSETS_API Result<std::vector<PackManifest>>
  MountPackSet(std::span<const std::string_view> pack_paths, SemVer host_api = kHostApiVersion,
               ZipLimits limits = {});

  /// Mounts engine Pack #0 from the first of these that looks like a pack: content/engine and
  /// content/engine.zip under the working directory, the same under the executable's directory and
  /// its parent (from `argv0`), bin/content/engine[.zip], then engine/assets. If that candidate
  /// fails to mount, later ones are not tried.
  [[nodiscard]] MOSAIC_ASSETS_API Result<PackManifest>
  MountEngineDefaults(std::string_view argv0 = {}, SemVer host_api = kHostApiVersion,
                      ZipLimits limits = {});

  /// Removes the mounts of one pack, so that it can be mounted again from a new file, and returns
  /// how many there were. Readers already open on it stay valid, and keep its .zip file open.
  MOSAIC_ASSETS_API size_t Unmount(std::string_view pack_id);
  /// Removes all mounts. Readers already open on zip packs stay valid.
  MOSAIC_ASSETS_API void ClearMounts();

  /// False when no mount has the file. Errors on a malformed virtual path, and on traversal or an
  /// escaping symlink in a directory mount.
  [[nodiscard]] MOSAIC_ASSETS_API Result<bool> Exists(std::string_view virtual_path) const;

  /// Whole asset from the highest-priority mount that has it; FileNotFound if none does.
  /// `out_attr`, if given, is written only on success. A read error in the winning mount is
  /// returned rather than falling back to a lower one.
  [[nodiscard]] MOSAIC_ASSETS_API Result<std::vector<u8>>
  ReadBytes(std::string_view virtual_path, AssetAttribution *out_attr = nullptr) const;

  /// Opens the asset ReadBytes would return, for chunked reads.
  [[nodiscard]] MOSAIC_ASSETS_API Result<AssetReader>
  OpenReader(std::string_view virtual_path) const;

  /// ReadBytes as a string. The bytes are not validated as UTF-8 and a BOM is kept.
  [[nodiscard]] MOSAIC_ASSETS_API Result<std::string>
  ReadText(std::string_view virtual_path, AssetAttribution *out_attr = nullptr) const;

  // Enumerates unique sorted virtual paths across all mounts matching `prefix`.
  //
  [[nodiscard]] MOSAIC_ASSETS_API Result<std::vector<std::string>>
  /// Unique virtual paths at or below `prefix` (whole path segments) across all mounts, sorted. One
  /// escaping symlink anywhere in a directory mount fails the whole call. Directory mounts are
  /// walked on every call.
  Enumerate(std::string_view prefix = {}) const;

  // Loads base JSON from the lowest-priority pack containing virtual_path, then
  // applies overlays from higher-priority packs in priority order using
  // RFC 7396 JSON Merge Patch (plus $append, $prepend, $remove array directives
  // and $mixins) with depth cap and pack provenance.
  [[nodiscard]] MOSAIC_ASSETS_API Result<PatchedJsonResult>
  /// Parses the lowest-priority copy of the file and applies each higher-priority copy on top as an
  /// RFC 7396 merge patch, extended with `$append`, `$prepend` and `$remove` array directives.
  /// `$mixins` (a path or array of paths) is resolved the same way and merged under the object that
  /// names it. `max_depth` is clamped to 128 and bounds both nesting and mixin recursion; document
  /// and node budgets bound total expansion. Cycles fail with InvalidArgument. Mounts cannot change
  /// while this runs.
  ResolvePatchedJson(std::string_view virtual_path, u32 max_depth = 32u) const;

private:
  struct Mount {
    std::string pack_id;
    i32 priority = 0;
    u64 mount_seq = 0;
    std::string mount_prefix;
    std::string canonical_root;
    std::shared_ptr<const ZipPack> zip;
  };

  [[nodiscard]] bool HasPackIdLocked(std::string_view pack_id) const noexcept;
  void InsertMountSortedLocked(Mount mount);
  [[nodiscard]] VoidResult InsertMountCheckedLocked(Mount mount);

  // Protects mounts_ and next_mount_seq_ across concurrent readers and mount
  // mutators.
  mutable std::shared_mutex mutex_;

  // Always kept sorted descending by (priority, mount_seq) so lookups scan
  // directly in priority order without per-call sorting.
  std::vector<Mount> mounts_;
  u64 next_mount_seq_ = 0;
};

} /* namespace mosaic */
