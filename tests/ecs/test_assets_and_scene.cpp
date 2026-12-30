#include <doctest.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include <mosaic/assets/assets.hpp>
#include <mosaic/assets/pack_manifest.hpp>
#include <mosaic/assets/zip_pack.hpp>
#include <mosaic/base/json.hpp>
#include <mosaic/base/path_arg.hpp>
#include <mosaic/ecs/components_core.hpp>
#include <mosaic/ecs/world.hpp>
#include <mosaic/scene/scene.hpp>
#include <mosaic/ecs/transforms.hpp>
#include <mosaic/ecs/world_hierarchy.hpp>

namespace {

namespace fs = std::filesystem;

class ScopedTempDir {
public:
  explicit ScopedTempDir(std::string_view tag) {
    static std::atomic<std::uint64_t> counter{0};
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto seq = counter.fetch_add(1, std::memory_order_relaxed);
    path_ = fs::temp_directory_path() / ("mosaic_p4c_" + std::string(tag) + "_" +
                                         std::to_string(stamp) + "_" + std::to_string(seq));
    fs::create_directories(path_);
  }

  ScopedTempDir(const ScopedTempDir &) = delete;
  ScopedTempDir &operator=(const ScopedTempDir &) = delete;

  ~ScopedTempDir() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }

  [[nodiscard]] const fs::path &Path() const noexcept { return path_; }

private:
  fs::path path_;
};

std::vector<u8> ToBytes(std::string_view sv) { return std::vector<u8>(sv.begin(), sv.end()); }

void WriteFileBytes(const fs::path &path, const std::vector<u8> &bytes) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  REQUIRE(out.is_open());
  if (!bytes.empty()) {
    out.write(reinterpret_cast<const char *>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
  }
  REQUIRE(out.good());
}

void WriteFileText(const fs::path &path, std::string_view text) {
  WriteFileBytes(path, ToBytes(text));
}

std::vector<u8> ReadFileBytes(const fs::path &path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  REQUIRE(in.is_open());
  const auto sz = in.tellg();
  REQUIRE(sz >= 0);
  in.seekg(0, std::ios::beg);
  std::vector<u8> buf(static_cast<std::size_t>(sz));
  if (!buf.empty()) {
    in.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
  }
  REQUIRE(in.good());
  return buf;
}

void AppendLe16(std::vector<u8> &out, u16 v) {
  out.push_back(static_cast<u8>(v & 0xFFu));
  out.push_back(static_cast<u8>((v >> 8u) & 0xFFu));
}

void AppendLe32(std::vector<u8> &out, u32 v) {
  out.push_back(static_cast<u8>(v & 0xFFu));
  out.push_back(static_cast<u8>((v >> 8u) & 0xFFu));
  out.push_back(static_cast<u8>((v >> 16u) & 0xFFu));
  out.push_back(static_cast<u8>((v >> 24u) & 0xFFu));
}

/* Builds a raw single-entry Store (method 0) PKZIP archive without path
 * validation */
/* so ZipPack::Open can be tested against malicious paths and bogus sizes. */
std::vector<u8> BuildRawSingleEntryZip(std::string_view entry_name, const std::vector<u8> &payload,
                                       u32 declared_uncompressed_override = 0u,
                                       bool override_uncompressed = false) {
  std::vector<u8> zip;
  const u32 comp_sz = static_cast<u32>(payload.size());
  const u32 uncomp_sz = override_uncompressed ? declared_uncompressed_override : comp_sz;
  const u16 name_len = static_cast<u16>(entry_name.size());

  /* Local File Header (0x04034B50) */
  const u32 lfh_offset = 0u;
  AppendLe32(zip, 0x04034B50u);
  AppendLe16(zip, 20u); /* version needed */
  AppendLe16(zip, 0u);  /* flags */
  AppendLe16(zip, 0u);  /* method: Store */
  AppendLe16(zip, 0u);  /* mod time */
  AppendLe16(zip, 0u);  /* mod date */
  AppendLe32(zip, 0u);  /* crc32 (unused when rejected earlier) */
  AppendLe32(zip, comp_sz);
  AppendLe32(zip, uncomp_sz);
  AppendLe16(zip, name_len);
  AppendLe16(zip, 0u); /* extra len */
  zip.insert(zip.end(), entry_name.begin(), entry_name.end());
  zip.insert(zip.end(), payload.begin(), payload.end());

  /* Central Directory Header (0x02014B50) */
  const u32 cd_offset = static_cast<u32>(zip.size());
  AppendLe32(zip, 0x02014B50u);
  AppendLe16(zip, 20u); /* version made by */
  AppendLe16(zip, 20u); /* version needed */
  AppendLe16(zip, 0u);  /* flags */
  AppendLe16(zip, 0u);  /* method: Store */
  AppendLe16(zip, 0u);  /* mod time */
  AppendLe16(zip, 0u);  /* mod date */
  AppendLe32(zip, 0u);  /* crc32 */
  AppendLe32(zip, comp_sz);
  AppendLe32(zip, uncomp_sz);
  AppendLe16(zip, name_len);
  AppendLe16(zip, 0u); /* extra len */
  AppendLe16(zip, 0u); /* comment len */
  AppendLe16(zip, 0u); /* disk start */
  AppendLe16(zip, 0u); /* internal attr */
  AppendLe32(zip, 0u); /* external attr */
  AppendLe32(zip, lfh_offset);
  zip.insert(zip.end(), entry_name.begin(), entry_name.end());
  const u32 cd_size = static_cast<u32>(zip.size()) - cd_offset;

  /* End of Central Directory (0x06054B50) */
  AppendLe32(zip, 0x06054B50u);
  AppendLe16(zip, 0u); /* disk number */
  AppendLe16(zip, 0u); /* cd start disk */
  AppendLe16(zip, 1u); /* entries on disk */
  AppendLe16(zip, 1u); /* total entries */
  AppendLe32(zip, cd_size);
  AppendLe32(zip, cd_offset);
  AppendLe16(zip, 0u); /* comment len */
  return zip;
}

struct VitalityComponent {
  int health = 0;
};

} /* namespace */

TEST_SUITE("AssetsAndScene") {

  TEST_CASE("ZipPack round-trip: Store align_4k + Deflate") {
    ScopedTempDir tmp("zip_roundtrip");
    const fs::path zip_path = tmp.Path() / "pack.zip";

    const std::string aligned_marker = "MOSAIC_ALIGNED_4K_STORE_PAYLOAD_0123456789ABCDEF";
    std::string deflate_text;
    for (int i = 0; i < 200; ++i) {
      deflate_text += "colonist_harvest_record_line_" + std::to_string(i) + "\n";
    }

    const std::vector<mosaic::ZipEntryInput> entries{
        mosaic::ZipEntryInput{
            .path = "blobs/aligned.bin",
            .data = ToBytes(aligned_marker),
            .compress = false,
            .align_4k = true,
        },
        mosaic::ZipEntryInput{
            .path = "data/records.txt",
            .data = ToBytes(deflate_text),
            .compress = true,
            .align_4k = false,
        },
    };

    auto write_res = mosaic::WriteZipArchive(zip_path.string(), entries);
    REQUIRE(write_res.has_value());

    /* Verify the Store align_4k entry payload is actually aligned on a
     * 4096-byte file boundary. */
    const std::vector<u8> raw_zip = ReadFileBytes(zip_path);
    const auto needle = ToBytes(aligned_marker);
    std::size_t found = raw_zip.size();
    for (std::size_t i = 0; i + needle.size() <= raw_zip.size(); ++i) {
      if (std::memcmp(raw_zip.data() + i, needle.data(), needle.size()) == 0) {
        found = i;
        break;
      }
    }
    REQUIRE(found < raw_zip.size());
    CHECK((found % 4096u) == 0u);

    auto open_res = mosaic::ZipPack::Open(zip_path.string());
    REQUIRE(open_res.has_value());
    const mosaic::ZipPack &pack = *open_res;

    CHECK(pack.Contains("blobs/aligned.bin"));
    CHECK(pack.Contains("data/records.txt"));
    CHECK_FALSE(pack.Contains("data/missing.txt"));

    const auto listed = pack.ListEntries();
    CHECK(listed.size() == 2u);

    auto read_store = pack.ReadEntry("blobs/aligned.bin");
    REQUIRE(read_store.has_value());
    CHECK(*read_store == ToBytes(aligned_marker));

    auto read_deflate = pack.ReadEntry("data/records.txt");
    REQUIRE(read_deflate.has_value());
    CHECK(*read_deflate == ToBytes(deflate_text));
  }

  TEST_CASE("ZipPack rejects corrupt, truncated, and oversized-header archives "
            "without bad_alloc") {
    ScopedTempDir tmp("zip_corrupt");

    /* 1. Truncated valid archive */
    const fs::path valid_path = tmp.Path() / "valid.zip";
    const std::vector<mosaic::ZipEntryInput> entries{
        mosaic::ZipEntryInput{
            .path = "a.txt", .data = ToBytes("hello world 1234567890"), .compress = true},
    };
    REQUIRE(mosaic::WriteZipArchive(valid_path.string(), entries).has_value());
    std::vector<u8> valid_bytes = ReadFileBytes(valid_path);
    REQUIRE(valid_bytes.size() > 24u);

    const fs::path trunc_path = tmp.Path() / "truncated.zip";
    WriteFileBytes(trunc_path, std::vector<u8>(valid_bytes.begin(), valid_bytes.begin() + 20));
    auto trunc_res = mosaic::ZipPack::Open(trunc_path.string());
    CHECK_FALSE(trunc_res.has_value());

    /* 2. Garbage bytes */
    const fs::path garbage_path = tmp.Path() / "garbage.zip";
    WriteFileText(garbage_path, "not a zip file at all - random garbage bytes 0xDEADBEEF");
    auto garbage_res = mosaic::ZipPack::Open(garbage_path.string());
    CHECK_FALSE(garbage_res.has_value());

    /* 3. Corrupt EOCD / Central Directory claiming huge uncompressed size (must
     * not throw bad_alloc) */
    const fs::path huge_path = tmp.Path() / "huge_claim.zip";
    const auto huge_zip = BuildRawSingleEntryZip("bomb.bin", ToBytes("tiny"), 0xFFFFFFFFu,
                                                 /*override_uncompressed=*/true);
    WriteFileBytes(huge_path, huge_zip);
    mosaic::ZipLimits tight_limits{};
    tight_limits.max_entry_uncompressed_bytes = 64u * 1024u;
    auto huge_open = mosaic::ZipPack::Open(huge_path.string(), tight_limits);
    if (huge_open.has_value()) {
      auto huge_read = huge_open->ReadEntry("bomb.bin");
      CHECK_FALSE(huge_read.has_value());
    } else {
      CHECK_FALSE(huge_open.has_value());
    }

    /* 4. Corrupt payload byte triggers CRC-32 / inflate failure */
    const fs::path crc_path = tmp.Path() / "crc_corrupt.zip";
    const std::vector<mosaic::ZipEntryInput> store_entries{
        mosaic::ZipEntryInput{
            .path = "check.txt", .data = ToBytes("integrity_payload_data"), .compress = false},
    };
    REQUIRE(mosaic::WriteZipArchive(crc_path.string(), store_entries).has_value());
    std::vector<u8> crc_bytes = ReadFileBytes(crc_path);
    const auto marker = ToBytes("integrity_payload_data");
    for (std::size_t i = 0; i + marker.size() <= crc_bytes.size(); ++i) {
      if (std::memcmp(crc_bytes.data() + i, marker.data(), marker.size()) == 0) {
        crc_bytes[i] ^= 0xFFu;
        break;
      }
    }
    WriteFileBytes(crc_path, crc_bytes);
    auto crc_open = mosaic::ZipPack::Open(crc_path.string());
    REQUIRE(crc_open.has_value());
    auto crc_read = crc_open->ReadEntry("check.txt");
    CHECK_FALSE(crc_read.has_value());
  }

  TEST_CASE("ZipPack rejects path traversal entries") {
    ScopedTempDir tmp("zip_traversal");

    /* WriteZipArchive should refuse unsafe paths directly. */
    const fs::path writer_reject_path = tmp.Path() / "writer_reject.zip";
    const std::vector<mosaic::ZipEntryInput> bad_entries{
        mosaic::ZipEntryInput{.path = "../secret.txt", .data = ToBytes("nope"), .compress = false},
    };
    CHECK_FALSE(mosaic::WriteZipArchive(writer_reject_path.string(), bad_entries).has_value());

    /* Hand-crafted archive containing "../secret.txt" must be rejected by
     * ZipPack::Open. */
    const fs::path raw_traversal_path = tmp.Path() / "raw_traversal.zip";
    WriteFileBytes(raw_traversal_path, BuildRawSingleEntryZip("../secret.txt", ToBytes("secret")));
    auto open_res = mosaic::ZipPack::Open(raw_traversal_path.string());
    CHECK_FALSE(open_res.has_value());
  }

  TEST_CASE("ZipPack enforces zip-bomb compression ratio cap") {
    ScopedTempDir tmp("zip_bomb");
    const fs::path bomb_path = tmp.Path() / "bomb.zip";

    /* 128 KB of zeros compresses to < 200 bytes (~600x ratio). */
    std::vector<u8> zeros(128u * 1024u, 0u);
    const std::vector<mosaic::ZipEntryInput> entries{
        mosaic::ZipEntryInput{.path = "zeros.bin", .data = std::move(zeros), .compress = true},
    };
    REQUIRE(mosaic::WriteZipArchive(bomb_path.string(), entries).has_value());

    mosaic::ZipLimits limits{};
    limits.max_compression_ratio = 10u;

    auto open_res = mosaic::ZipPack::Open(bomb_path.string(), limits);
    if (open_res.has_value()) {
      auto read_res = open_res->ReadEntry("zeros.bin");
      CHECK_FALSE(read_res.has_value());
    } else {
      CHECK_FALSE(open_res.has_value());
    }
  }

  TEST_CASE("InstantiateScene rejects another schema_version") {
    mosaic::ecs::World world;
    const mosaic::serialize::TypeRegistry registry;
    const auto future = mosaic::scene::InstantiateSceneFromJsonText(
        world, R"({"schema_version": 2, "entities": [{}]})", registry);
    REQUIRE_FALSE(future.has_value());
    CHECK(future.error().category == mosaic::ErrorCategory::UnsupportedFormat);
    CHECK(world.EntityCount() == 0u);
  }

  TEST_CASE("Pack file system paths are UTF-8") {
    /* "t\xC3\xA9st-\xD0\xB6": no single ANSI code page but UTF-8 holds both letters. */
    const std::string name = "mosaic_utf8_t\xC3\xA9st-\xD0\xB6";
    const fs::path root = fs::temp_directory_path() / mosaic::PathFromUtf8<fs::path>(name);
    fs::remove_all(root);
    const fs::path dir = root / "pack";
    fs::create_directories(dir);
    const fs::path file = dir / mosaic::PathFromUtf8<fs::path>(name + ".txt");
    std::ofstream(file) << "hi";
    const auto utf8 = [](const fs::path &p) { return std::string(mosaic::PathArg(p).Utf8()); };

    mosaic::Assets assets;
    REQUIRE(assets.MountDirectory("loose", utf8(dir)).has_value());
    CHECK(assets.ReadText(name + ".txt").has_value());
    const auto listed = assets.Enumerate();
    REQUIRE(listed.has_value());
    CHECK(*listed == std::vector<std::string>{name + ".txt"});

    const std::string zip = utf8(root / mosaic::PathFromUtf8<fs::path>(name + ".zip"));
    mosaic::ZipStreamWriter writer;
    REQUIRE(writer.Begin(zip).has_value());
    REQUIRE(writer.AddFileFromDisk("a.txt", utf8(file)).has_value());
    REQUIRE(writer.Finish().has_value());
    REQUIRE(assets.MountZip("zipped", zip, 1, "z").has_value());
    CHECK(assets.ReadText("z/a.txt").has_value());

    /* An abandoned rewrite leaves the finished archive alone. */
    {
      mosaic::ZipStreamWriter abandoned;
      const std::string other = utf8(root / "other.zip");
      REQUIRE(mosaic::WriteZipArchive(other, {}).has_value());
      const auto size = fs::file_size(root / "other.zip");
      REQUIRE(abandoned.Begin(other).has_value());
      CHECK(fs::file_size(root / "other.zip") == size);
    }
    CHECK(fs::exists(root / "other.zip"));
    CHECK_FALSE(fs::exists(root / "other.zip.tmp"));
    std::error_code ec;
    fs::remove_all(root, ec);
  }

  TEST_CASE("Assets C10 symlink-escape rejection") {
    ScopedTempDir tmp("c10_symlink");
    const fs::path outside_file = tmp.Path() / "outside_secret.txt";
    const fs::path mod_root = tmp.Path() / "loose_mod";
    fs::create_directories(mod_root);

    WriteFileText(outside_file, "TOP_SECRET_OUTSIDE_MOUNT");
    WriteFileText(mod_root / "safe.txt", "safe_content");

    const fs::path escaping_link = mod_root / "escape.txt";
    fs::create_symlink(outside_file, escaping_link);

    mosaic::Assets assets;
    REQUIRE(assets.MountDirectory("loose.mod", mod_root.string(), 0).has_value());

    /* Safe file inside mount works normally. */
    auto safe_exists = assets.Exists("safe.txt");
    REQUIRE(safe_exists.has_value());
    CHECK(*safe_exists);
    auto safe_text = assets.ReadText("safe.txt");
    REQUIRE(safe_text.has_value());
    CHECK(*safe_text == "safe_content");

    /* Escaping symlink MUST be rejected with an Error across Exists, ReadBytes,
     * and ReadText. */
    auto esc_exists = assets.Exists("escape.txt");
    CHECK_FALSE(esc_exists.has_value());

    auto esc_bytes = assets.ReadBytes("escape.txt");
    CHECK_FALSE(esc_bytes.has_value());

    auto esc_text = assets.ReadText("escape.txt");
    CHECK_FALSE(esc_text.has_value());

    /* Direct path traversal must also be rejected with an Error. */
    CHECK_FALSE(assets.Exists("../outside_secret.txt").has_value());
    CHECK_FALSE(assets.ReadBytes("../outside_secret.txt").has_value());
    CHECK_FALSE(assets.ReadText("../outside_secret.txt").has_value());
  }

  TEST_CASE("Assets clean session remounting without process restart") {
    ScopedTempDir tmp("remount");
    const fs::path base_zip = tmp.Path() / "base.zip";
    const fs::path mod1_zip = tmp.Path() / "mod1.zip";
    const fs::path mod2_zip = tmp.Path() / "mod2.zip";

    REQUIRE(mosaic::WriteZipArchive(
                base_zip.string(),
                std::vector<mosaic::ZipEntryInput>{
                    {.path = "config/mode.txt", .data = ToBytes("base"), .compress = true},
                })
                .has_value());
    REQUIRE(
        mosaic::WriteZipArchive(
            mod1_zip.string(),
            std::vector<mosaic::ZipEntryInput>{
                {.path = "config/mode.txt", .data = ToBytes("mod_one"), .compress = true},
                {.path = "config/only_mod1.txt", .data = ToBytes("ephemeral"), .compress = true},
            })
            .has_value());
    REQUIRE(mosaic::WriteZipArchive(
                mod2_zip.string(),
                std::vector<mosaic::ZipEntryInput>{
                    {.path = "config/mode.txt", .data = ToBytes("mod_two"), .compress = true},
                })
                .has_value());

    mosaic::Assets assets;

    /* Session 1: base + mod1 */
    REQUIRE(assets.MountZip("base", base_zip.string(), 0).has_value());
    REQUIRE(assets.MountZip("mod.one", mod1_zip.string(), 10).has_value());
    mosaic::AssetAttribution attr{};
    auto s1 = assets.ReadText("config/mode.txt", &attr);
    REQUIRE(s1.has_value());
    CHECK(*s1 == "mod_one");
    CHECK(attr.pack_id == "mod.one");
    auto only1 = assets.Exists("config/only_mod1.txt");
    REQUIRE(only1.has_value());
    CHECK(*only1);

    CHECK(assets.Unmount("no such pack") == 0u);
    CHECK(assets.Unmount("mod.one") == 1u);
    CHECK(assets.ReadText("config/mode.txt").value_or("") == "base");
    /* The archive is not held any more, so a new one can take its place. */
    fs::copy_file(mod2_zip, mod1_zip, fs::copy_options::overwrite_existing);
    REQUIRE(assets.MountZip("mod.one", mod1_zip.string(), 10).has_value());
    CHECK(assets.ReadText("config/mode.txt").value_or("") == "mod_two");

    /* ClearMounts + Session 2: base + mod2 in the same process */
    assets.ClearMounts();
    auto after_clear = assets.Exists("config/mode.txt");
    REQUIRE(after_clear.has_value());
    CHECK_FALSE(*after_clear);

    REQUIRE(assets.MountZip("base", base_zip.string(), 0).has_value());
    REQUIRE(assets.MountZip("mod.two", mod2_zip.string(), 10).has_value());

    mosaic::AssetAttribution attr2{};
    auto s2 = assets.ReadText("config/mode.txt", &attr2);
    REQUIRE(s2.has_value());
    CHECK(*s2 == "mod_two");
    CHECK(attr2.pack_id == "mod.two");

    auto stale = assets.Exists("config/only_mod1.txt");
    REQUIRE(stale.has_value());
    CHECK_FALSE(*stale);
  }

  TEST_CASE("pack.json parsing and ResolvePackOrder reject missing deps, "
            "conflicts, and cycles") {
    const auto base_res = mosaic::ParsePackManifest(R"({
    "id": "game.base",
    "version": "1.0.0",
    "host_api": "^1.0.0",
    "load_order": 0
  })");
    REQUIRE(base_res.has_value());
    CHECK(base_res->id == "game.base");
    CHECK(base_res->version == mosaic::SemVer{1, 0, 0});

    const auto mod_res = mosaic::ParsePackManifest(R"({
    "id": "game.balance",
    "version": "1.1.0",
    "host_api": "^1.0.0",
    "load_order": 10,
    "deps": [{"id": "game.base", "version": "^1.0.0"}]
  })");
    REQUIRE(mod_res.has_value());

    /* Valid resolution: base before balance */
    {
      const std::vector<mosaic::PackManifest> packs{*mod_res, *base_res};
      auto order = mosaic::ResolvePackOrder(packs, mosaic::SemVer{1, 0, 0});
      REQUIRE(order.has_value());
      REQUIRE(order->size() == 2u);
      CHECK((*order)[0]->id == "game.base");
      CHECK((*order)[1]->id == "game.balance");
    }

    /* Missing dependency rejected with named error */
    {
      const std::vector<mosaic::PackManifest> packs{*mod_res};
      auto order = mosaic::ResolvePackOrder(packs, mosaic::SemVer{1, 0, 0});
      CHECK_FALSE(order.has_value());
      CHECK(order.error().message.find("game.base") != std::string::npos);
    }

    /* Conflict rejected with named error */
    {
      const auto conflict_mod = mosaic::ParsePackManifest(R"({
      "id": "game.hardcore",
      "version": "1.0.0",
      "host_api": "^1.0.0",
      "deps": [{"id": "game.base", "version": "^1.0.0"}],
      "conflicts": ["game.balance"]
    })");
      REQUIRE(conflict_mod.has_value());

      const std::vector<mosaic::PackManifest> packs{*base_res, *mod_res, *conflict_mod};
      auto order = mosaic::ResolvePackOrder(packs, mosaic::SemVer{1, 0, 0});
      CHECK_FALSE(order.has_value());
      CHECK(order.error().message.find("game.balance") != std::string::npos);
    }

    /* Cycle rejected with named cycle path */
    {
      const auto cyc_a = mosaic::ParsePackManifest(R"({
      "id": "cyc.a",
      "version": "1.0.0",
      "host_api": "^1.0.0",
      "deps": [{"id": "cyc.b", "version": "^1.0.0"}]
    })");
      const auto cyc_b = mosaic::ParsePackManifest(R"({
      "id": "cyc.b",
      "version": "1.0.0",
      "host_api": "^1.0.0",
      "deps": [{"id": "cyc.a", "version": "^1.0.0"}]
    })");
      REQUIRE(cyc_a.has_value());
      REQUIRE(cyc_b.has_value());

      const std::vector<mosaic::PackManifest> packs{*cyc_a, *cyc_b};
      auto order = mosaic::ResolvePackOrder(packs, mosaic::SemVer{1, 0, 0});
      CHECK_FALSE(order.has_value());
      CHECK(order.error().message.find("cyc.a") != std::string::npos);
      CHECK(order.error().message.find("cyc.b") != std::string::npos);
    }
  }

  TEST_CASE("ResolvePatchedJson merges base + mod overrides with "
            "$append/$remove and provenance") {
    ScopedTempDir tmp("patched_json");
    const fs::path base_dir = tmp.Path() / "base";
    const fs::path mod_dir = tmp.Path() / "mod_balance";

    WriteFileText(base_dir / "data/colonist.json", R"({
    "carry_capacity": 10,
    "deprecated_flag": true,
    "stats": {
      "speed": 4,
      "stamina": 100
    },
    "tags": ["base", "legacy", "worker"]
  })");

    WriteFileText(mod_dir / "data/colonist.json", R"({
    "carry_capacity": 20,
    "deprecated_flag": null,
    "stats": {
      "speed": 6
    },
    "tags": {
      "$remove": ["legacy"],
      "$append": ["balanced", "fast"]
    }
  })");

    mosaic::Assets assets;
    REQUIRE(assets.MountDirectory("pack.base", base_dir.string(), 0).has_value());
    REQUIRE(assets.MountDirectory("pack.balance", mod_dir.string(), 10).has_value());

    auto res = assets.ResolvePatchedJson("data/colonist.json");
    REQUIRE(res.has_value());

    const mosaic::JsonView v = res->value.View();
    const mosaic::JsonView stats = v.Find("stats").value_or(mosaic::JsonView{});
    CHECK(v.Find("carry_capacity").value_or(mosaic::JsonView{}).AsI64().value_or(0) == 20);
    CHECK_FALSE(v.Contains("deprecated_flag"));
    CHECK(stats.Find("speed").value_or(mosaic::JsonView{}).AsI64().value_or(0) == 6);
    CHECK(stats.Find("stamina").value_or(mosaic::JsonView{}).AsI64().value_or(0) == 100);
    const auto tags = mosaic::JsonValue::Parse(R"(["base", "worker", "balanced", "fast"])");
    REQUIRE(tags.has_value());
    CHECK(v.Find("tags").value_or(mosaic::JsonView{}) == tags->View());

    REQUIRE(res->applied_packs.size() == 2u);
    CHECK(res->applied_packs[0] == "pack.base");
    CHECK(res->applied_packs[1] == "pack.balance");
  }

  TEST_CASE("Scene instantiation, v1->v2 schema migration, and SerializeScene "
            "pack provenance") {
    mosaic::serialize::TypeRegistry registry;

    auto vitality = mosaic::serialize::DescribeComponent<VitalityComponent>(
        "vitality", "Vitality", "Tests", mosaic::serialize::kCompSnapshot);
    vitality.schema_version = 2u;
    vitality.read_json = [](mosaic::ecs::World &world, mosaic::ecs::Entity entity,
                            mosaic::JsonView data) -> mosaic::VoidResult {
      const std::optional<mosaic::JsonView> health = data.Find("health");
      if (!health || !health->IsInteger()) {
        return std::unexpected(mosaic::Error{mosaic::ErrorCategory::ParseFailure,
                                             "vitality v2 requires integer 'health'"});
      }
      world.Add<VitalityComponent>(
          entity, VitalityComponent{static_cast<int>(health->AsI64().value_or(0))});
      return {};
    };
    vitality.write_json = [](const mosaic::ecs::World &world,
                             mosaic::ecs::Entity entity) -> mosaic::Result<mosaic::JsonValue> {
      const auto *comp = world.TryGet<VitalityComponent>(entity);
      if (!comp)
        return mosaic::JsonValue::Null();
      mosaic::JsonValue out = mosaic::JsonValue::Object();
      if (auto r = out.Set("health", mosaic::JsonValue(comp->health)); !r)
        return std::unexpected(std::move(r.error()));
      return out;
    };
    REQUIRE(registry.Register(std::move(vitality)).has_value());

    /* v1 -> v2 migrator: rename "hp" -> "health" and scale value by 2. */
    REQUIRE(registry
                .RegisterMigrator(
                    "vitality", 1u, 2u,
                    [](mosaic::JsonValue &comp_json) -> mosaic::VoidResult {
                      const std::optional<mosaic::JsonValue> hp = comp_json.Take("hp");
                      const mosaic::Result<i64> old_hp =
                          hp ? hp->View().AsI64()
                             : std::unexpected(mosaic::Error{mosaic::ErrorCategory::ParseFailure,
                                                             "vitality v1 requires integer 'hp'"});
                      if (!old_hp)
                        return std::unexpected(old_hp.error());
                      return comp_json.Set("health", mosaic::JsonValue(*old_hp * 2));
                    })
                .has_value());

    const auto scene_v1 = mosaic::JsonValue::Parse(R"json({
      "schema_version": 1,
      "packs": [{"id": "colony.base", "version": "1.0.0"},
                {"id": "colony.mod_balance", "version": "1.2.0"}],
      "entities": [
        {"name": "OutpostRoot", "parent": null, "components": {
          "name": {"version": 1, "data": {"name": "OutpostRoot"}},
          "transform": {"version": 1, "data": {"position": [10.0, 0.0, 0.0]}}}},
        {"name": "ColonistAlpha", "parent": "OutpostRoot", "components": {
          "name": {"version": 1, "data": {"name": "ColonistAlpha"}},
          "transform": {"version": 1, "data": {"position": [2.0, 0.0, 0.0]}},
          "vitality": {"version": 1, "data": {"hp": 50}}}}
      ]})json");
    REQUIRE(scene_v1.has_value());

    mosaic::ecs::World world;
    auto loaded = mosaic::scene::InstantiateScene(world, scene_v1->View(), registry);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->entities.size() == 2u);
    CHECK(loaded->migrations_applied == 1u);
    REQUIRE(loaded->source_packs.size() == 2u);
    CHECK(loaded->source_packs[0] == mosaic::scene::PackVersionRecord{"colony.base", "1.0.0"});
    CHECK(loaded->source_packs[1] ==
          mosaic::scene::PackVersionRecord{"colony.mod_balance", "1.2.0"});

    const mosaic::ecs::Entity colonist = loaded->entities[1];
    REQUIRE(world.Has<VitalityComponent>(colonist));
    CHECK(world.Get<VitalityComponent>(colonist).health == 100);

    mosaic::scene::UpdateSceneTransforms(world, 1u, true);
    REQUIRE(world.Has<mosaic::ecs::WorldTransformComponent>(colonist));
    CHECK(world.Get<mosaic::ecs::WorldTransformComponent>(colonist).world[3][0] ==
          doctest::Approx(12.0f));

    /* SerializeScene preserves active_packs and writes migrated v2 component
     * schema. */
    const std::vector<mosaic::scene::PackVersionRecord> active_packs{
        {"colony.base", "1.0.0"},
        {"colony.mod_balance", "1.2.0"},
    };
    auto serialized =
        mosaic::scene::SerializeScene(world, loaded->entities, registry, active_packs);
    REQUIRE(serialized.has_value());
    const auto str_at = [](mosaic::JsonView obj, std::string_view key) {
      return obj.Find(key).value_or(mosaic::JsonView{}).AsString().value_or("");
    };
    const auto int_at = [](mosaic::JsonView obj, std::string_view key) {
      return obj.Find(key).value_or(mosaic::JsonView{}).AsI64().value_or(-1);
    };
    const mosaic::JsonView packs = serialized->Find("packs").value_or(mosaic::JsonView{});
    REQUIRE(packs.Size() == 2u);
    CHECK(str_at(packs.At(0), "id") == "colony.base");
    CHECK(str_at(packs.At(1), "id") == "colony.mod_balance");
    CHECK(str_at(packs.At(1), "version") == "1.2.0");

    const mosaic::JsonView saved_vit = serialized->Find("entities")
                                           .value_or(mosaic::JsonView{})
                                           .At(1)
                                           .Find("components")
                                           .value_or(mosaic::JsonView{})
                                           .Find("vitality")
                                           .value_or(mosaic::JsonView{});
    CHECK(int_at(saved_vit, "version") == 2);
    CHECK(int_at(saved_vit.Find("data").value_or(mosaic::JsonView{}), "health") == 100);

    /* Round-trip into a fresh world requires zero migrations and preserves
     * packs + health. */
    mosaic::ecs::World world2;
    auto reloaded = mosaic::scene::InstantiateScene(world2, serialized->View(), registry);
    REQUIRE(reloaded.has_value());
    CHECK(reloaded->migrations_applied == 0u);
    CHECK(reloaded->source_packs == active_packs);
    REQUIRE(reloaded->entities.size() == 2u);
    CHECK(world2.Get<VitalityComponent>(reloaded->entities[1]).health == 100);
  }

  TEST_CASE("ResolvePatchedJson enforces mixin node budget and preserves overlay directives") {
    ScopedTempDir tmp("mixin_safety");
    const fs::path base = tmp.Path() / "base";
    const fs::path mod = tmp.Path() / "mod";
    fs::create_directories(base);
    fs::create_directories(mod);

    const auto write = [](const fs::path &p, std::string_view text) {
      std::ofstream out(p, std::ios::binary);
      out << text;
    };
    // Diamond mixin DAG that would explode exponentially without node-budget charging on cache
    // hits.
    write(base / "l0.json", R"({"leaf": [1,2,3,4,5,6,7,8]})");
    for (int i = 1; i <= 14; ++i) {
      const std::string prev = "l" + std::to_string(i - 1) + ".json";
      write(base / ("l" + std::to_string(i) + ".json"),
            "{\"a\":{\"$mixins\":\"" + prev + "\"},\"b\":{\"$mixins\":\"" + prev +
                "\"},\"c\":{\"$mixins\":\"" + prev + "\"},\"d\":{\"$mixins\":\"" + prev + "\"}}");
    }
    write(base / "item.json", R"({"keep": 1, "drop_me": 2, "tags": ["base"]})");
    write(base / "mx.json", R"({"from_mixin": true})");
    write(mod / "item.json",
          R"({"$mixins": "mx.json", "drop_me": null, "tags": {"$append": ["mod"]}})");

    mosaic::Assets assets;
    REQUIRE(assets.MountDirectory("base", base.string(), 0).has_value());
    REQUIRE(assets.MountDirectory("mod", mod.string(), 10).has_value());

    const auto boom = assets.ResolvePatchedJson("l14.json", 64u);
    CHECK_FALSE(boom.has_value());

    const auto merged = assets.ResolvePatchedJson("item.json");
    REQUIRE(merged.has_value());
    CHECK(merged->value.Contains("keep"));
    CHECK(merged->value.Contains("from_mixin"));
    CHECK_FALSE(merged->value.Contains("drop_me"));
    const auto tags = merged->value.Find("tags");
    REQUIRE(tags.has_value());
    REQUIRE(tags->Size() == 2u);
    CHECK(*tags->At(0).AsString() == "base");
    CHECK(*tags->At(1).AsString() == "mod");

    // Reject NTFS alternate data stream colons anywhere in virtual path.
    CHECK_FALSE(assets.Exists("item.json:$DATA").has_value());
  }

  TEST_CASE("ResolvePatchedJson enforces cumulative decoded byte budget on $mixins") {
    ScopedTempDir tmp("mixin_byte_budget");
    const fs::path base = tmp.Path() / "base";
    fs::create_directories(base);

    /* 1 MiB leaf string referenced 200 times (~200 MiB > 128 MiB budget) with
       very few JSON nodes (far below the 1,000,000 node cap). */
    const std::string payload(1024u * 1024u, 'x');
    WriteFileText(base / "leaf.json", "{\"blob\":\"" + payload + "\"}");

    std::string layer1 = "{";
    for (int i = 0; i < 20; ++i) {
      if (i > 0) {
        layer1 += ",";
      }
      layer1 += "\"k" + std::to_string(i) + "\":{\"$mixins\":\"leaf.json\"}";
    }
    layer1 += "}";
    WriteFileText(base / "layer1.json", layer1);

    std::string root = "{";
    for (int i = 0; i < 10; ++i) {
      if (i > 0) {
        root += ",";
      }
      root += "\"g" + std::to_string(i) + "\":{\"$mixins\":\"layer1.json\"}";
    }
    root += "}";
    WriteFileText(base / "root.json", root);

    mosaic::Assets assets;
    REQUIRE(assets.MountDirectory("base", base.string(), 0).has_value());

    const auto res = assets.ResolvePatchedJson("root.json", 32u);
    CHECK_FALSE(res.has_value());
  }

  TEST_CASE("ZipPack rejects local file header vs central directory mismatches") {
    ScopedTempDir tmp("zip_lfh_mismatch");
    const fs::path zip_path = tmp.Path() / "valid.zip";

    const std::vector<u8> payload{'h', 'e', 'l', 'l', 'o', ' ', 'z', 'i', 'p'};
    const std::array<mosaic::ZipEntryInput, 1> entries = {
        mosaic::ZipEntryInput{.path = "data/hello.txt", .data = payload, .compress = false},
    };
    REQUIRE(mosaic::WriteZipArchive(zip_path.string(), entries).has_value());

    std::ifstream ifs(zip_path, std::ios::binary);
    REQUIRE(ifs.is_open());
    const std::vector<u8> good_bytes((std::istreambuf_iterator<char>(ifs)),
                                     std::istreambuf_iterator<char>());
    REQUIRE(good_bytes.size() > 45u);

    /* Tamper LFH compression method (offset 8..9): change Store (0) to Deflate (8). */
    {
      std::vector<u8> bad = good_bytes;
      bad[8] = 8u;
      auto pack = mosaic::ZipPack::OpenMemory(bad);
      REQUIRE(pack.has_value());
      CHECK_FALSE(pack->ReadEntry("data/hello.txt").has_value());
    }

    /* Tamper LFH encryption flag (offset 6, bit 0). */
    {
      std::vector<u8> bad = good_bytes;
      bad[6] |= 0x01u;
      auto pack = mosaic::ZipPack::OpenMemory(bad);
      REQUIRE(pack.has_value());
      CHECK_FALSE(pack->ReadEntry("data/hello.txt").has_value());
    }

    /* Tamper LFH compressed size (offset 18..21) while bit 3 is clear. */
    {
      std::vector<u8> bad = good_bytes;
      bad[18] ^= 0x01u;
      auto pack = mosaic::ZipPack::OpenMemory(bad);
      REQUIRE(pack.has_value());
      CHECK_FALSE(pack->ReadEntry("data/hello.txt").has_value());
    }

    /* Tamper LFH filename bytes (offset 30..43). */
    {
      std::vector<u8> bad = good_bytes;
      bad[30] = 'X';
      auto pack = mosaic::ZipPack::OpenMemory(bad);
      REQUIRE(pack.has_value());
      CHECK_FALSE(pack->ReadEntry("data/hello.txt").has_value());
    }
  }

} /* TEST_SUITE("AssetsAndScene") */
