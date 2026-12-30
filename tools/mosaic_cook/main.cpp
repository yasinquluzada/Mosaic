#include <mosaic/assets/pack_manifest.hpp>
#include <mosaic/assets/texture_loader.hpp>
#include <mosaic/assets/zip_pack.hpp>
#include <mosaic/base/path_arg.hpp>
#include <mosaic/modules/semver.hpp>
#include <mosaic/platform/process.hpp>
#include <mosaic_internal/bounded_json.hpp>

#include "cook_args.hpp"
#include "depfile.hpp"
#include "file_io.hpp"
#include "ktx2_writer.hpp"
#include "mesh_cook.hpp"
#include "spirv_reflect.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace fs = std::filesystem;

namespace {

constexpr u32 kSpirvMagic = 0x07230203u;

/* The engine takes UTF-8; argv and fs::path::string() are in the ANSI code page on Windows. */
[[nodiscard]] std::string Utf8(const fs::path &path) {
  const auto u8 = path.generic_u8string();
  return {u8.begin(), u8.end()};
}

void PrintUsage(std::ostream &os) {
  os << "Usage:\n"
     << "  mosaic-cook validate-pack <dir-or-zip>\n"
     << "  mosaic-cook pack-zip <input-dir> <output.zip>\n"
     << "  mosaic-cook reflect-spv <input.spv> <output.spv.json>\n"
     << "  mosaic-cook reflect-slang <input.slang> <output.json> [--slangc <path>] "
        "[--entry <name>] [--stage <stage>] [--target <target>] [--include <dir>]\n"
     << "  mosaic-cook cook-shader <input.slang> <output> [--slangc <path>] [--entry <name>] "
        "[--stage <stage>] [--target <spirv|dxil|metal|hlsl>] [--include <dir>] "
        "[--reflect <out.spv.json>] [--slang-reflect <out.json>] [--depfile <out.d>] "
        "[--debug|--release]\n"
     << "  mosaic-cook cook-texture <input.png|jpg> <output.ktx2> [--bc7|--bc4|--bc5] "
        "[--mipmaps] [--srgb|--linear]\n"
     << "  mosaic-cook cook-mesh <input.fbx|obj> <output.glb> [--skeleton <character>]\n"
     << "stage: vertex, fragment, compute, hull, domain\n";
}

[[nodiscard]] std::string ToLowerAscii(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

[[nodiscard]] bool ReadFileBytes(const fs::path &path, std::vector<u8> &out, std::string &err) {
  auto bytes = mosaic::cook::ReadFileBytes(path);
  if (!bytes) {
    err = bytes.error().message;
    return false;
  }
  out = std::move(*bytes);
  return true;
}

[[nodiscard]] bool IsSafeRelativePath(std::string_view path) {
  if (path.empty() || path.find('\0') != std::string_view::npos ||
      path.find('\\') != std::string_view::npos || path.front() == '/') {
    return false;
  }
  if (path.size() >= 2 && std::isalpha(static_cast<unsigned char>(path[0])) && path[1] == ':') {
    return false;
  }
  std::size_t start = 0;
  while (start <= path.size()) {
    const std::size_t slash = path.find('/', start);
    const std::size_t end = (slash == std::string_view::npos) ? path.size() : slash;
    const std::string_view seg = path.substr(start, end - start);
    if (seg.empty() || seg == "." || seg == "..") {
      return false;
    }
    if (slash == std::string_view::npos)
      break;
    start = slash + 1;
  }
  return true;
}

[[nodiscard]] bool IsPathWithinRoot(const fs::path &canonical_root,
                                    const fs::path &canonical_candidate) {
  auto root_it = canonical_root.begin();
  auto cand_it = canonical_candidate.begin();
  for (; root_it != canonical_root.end(); ++root_it, ++cand_it) {
    if (cand_it == canonical_candidate.end() || *cand_it != *root_it) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool ShouldStoreAligned4k(std::string_view ext_lower) {
  static constexpr std::array<std::string_view, 6> kStoredAlignedExts = {".ktx2", ".ogg", ".wav",
                                                                         ".glb",  ".spv", ".png"};
  return std::find(kStoredAlignedExts.begin(), kStoredAlignedExts.end(), ext_lower) !=
         kStoredAlignedExts.end();
}

int CmdValidatePack(const fs::path &target) {
  std::error_code ec;
  if (!fs::exists(target, ec)) {
    std::cerr << "error: pack path does not exist: " << target.string() << "\n";
    return 1;
  }

  if (fs::is_directory(target, ec)) {
    const fs::path manifest_path = target / "pack.json";
    if (!fs::is_regular_file(manifest_path, ec)) {
      std::cerr << "error: missing pack.json in directory: " << target.string() << "\n";
      return 1;
    }

    std::vector<u8> raw_bytes;
    std::string io_err;
    if (!ReadFileBytes(manifest_path, raw_bytes, io_err)) {
      std::cerr << "error: " << io_err << "\n";
      return 1;
    }

    const std::string_view json_text(reinterpret_cast<const char *>(raw_bytes.data()),
                                     raw_bytes.size());
    const auto manifest = mosaic::ParsePackManifest(json_text);
    if (!manifest) {
      std::cerr << "error: invalid pack.json: " << manifest.error().message << "\n";
      return 1;
    }

    std::cout << "OK: valid directory pack '" << manifest->id << "' v"
              << mosaic::ToString(manifest->version) << " (load_order=" << manifest->load_order
              << ")\n";
    return 0;
  }

  auto zip = mosaic::ZipPack::Open(Utf8(target));
  if (!zip) {
    std::cerr << "error: failed to open zip pack '" << target.string()
              << "': " << zip.error().message << "\n";
    return 1;
  }

  if (!zip->Contains("pack.json")) {
    std::cerr << "error: missing pack.json in zip archive: " << target.string() << "\n";
    return 1;
  }

  auto manifest_bytes = zip->ReadEntry("pack.json");
  if (!manifest_bytes) {
    std::cerr << "error: failed to read pack.json from zip: " << manifest_bytes.error().message
              << "\n";
    return 1;
  }

  const std::string_view json_text(reinterpret_cast<const char *>(manifest_bytes->data()),
                                   manifest_bytes->size());
  const auto manifest = mosaic::ParsePackManifest(json_text);
  if (!manifest) {
    std::cerr << "error: invalid pack.json: " << manifest.error().message << "\n";
    return 1;
  }

  std::cout << "OK: valid zip pack '" << manifest->id << "' v"
            << mosaic::ToString(manifest->version) << " (load_order=" << manifest->load_order
            << ")\n";
  return 0;
}

int CmdPackZip(const fs::path &input_dir, const fs::path &output_zip) {
  std::error_code ec;
  if (!fs::exists(input_dir, ec) || !fs::is_directory(input_dir, ec)) {
    std::cerr << "error: input directory does not exist or is not a directory: "
              << input_dir.string() << "\n";
    return 1;
  }

  const fs::path canonical_root = fs::canonical(input_dir, ec);
  if (ec) {
    std::cerr << "error: failed to canonicalize input directory: " << ec.message() << "\n";
    return 1;
  }

  struct PackFileEntry {
    std::string rel_path;
    fs::path disk_path;
    bool align_4k = false;
    bool compress = true;
  };

  std::vector<PackFileEntry> entries;
  std::size_t stored_aligned_count = 0;
  std::size_t deflated_count = 0;

  fs::recursive_directory_iterator it(input_dir, ec);
  if (ec) {
    std::cerr << "error: failed to traverse input directory: " << ec.message() << "\n";
    return 1;
  }
  const fs::recursive_directory_iterator end;
  while (it != end) {
    const fs::directory_entry &dir_entry = *it;
    const bool is_dir = dir_entry.is_directory(ec);
    if (ec) {
      std::cerr << "error: failed to stat directory entry: " << ec.message() << "\n";
      return 1;
    }
    if (!is_dir) {
      const bool is_reg = dir_entry.is_regular_file(ec);
      if (ec) {
        std::cerr << "error: failed to stat file entry: " << ec.message() << "\n";
        return 1;
      }
      if (is_reg) {
        const fs::path canonical_file = fs::canonical(dir_entry.path(), ec);
        if (ec || !IsPathWithinRoot(canonical_root, canonical_file)) {
          std::cerr << "error: file escapes input directory: " << dir_entry.path().string() << "\n";
          return 1;
        }

        const fs::path rel = fs::relative(dir_entry.path(), input_dir, ec);
        const std::string rel_path = Utf8(rel);
        if (ec || !IsSafeRelativePath(rel_path)) {
          std::cerr << "error: unsafe relative path: " << rel_path << "\n";
          return 1;
        }

        PackFileEntry item{};
        item.rel_path = rel_path;
        item.disk_path = dir_entry.path();

        const std::string ext_lower = ToLowerAscii(dir_entry.path().extension().string());
        if (ShouldStoreAligned4k(ext_lower)) {
          item.compress = false;
          item.align_4k = true;
          ++stored_aligned_count;
        } else {
          item.compress = true;
          item.align_4k = false;
          ++deflated_count;
        }

        entries.push_back(std::move(item));
      }
    }

    it.increment(ec);
    if (ec) {
      std::cerr << "error: failed while traversing input directory: " << ec.message() << "\n";
      return 1;
    }
  }

  std::sort(entries.begin(), entries.end(),
            [](const PackFileEntry &a, const PackFileEntry &b) { return a.rel_path < b.rel_path; });

  if (output_zip.has_parent_path()) {
    fs::create_directories(output_zip.parent_path(), ec);
    if (ec) {
      std::cerr << "error: failed to create output parent directory: " << ec.message() << "\n";
      return 1;
    }
  }

  mosaic::ZipStreamWriter writer;
  const auto begin_res = writer.Begin(Utf8(output_zip));
  if (!begin_res) {
    std::cerr << "error: failed to open zip archive '" << output_zip.string()
              << "': " << begin_res.error().message << "\n";
    return 1;
  }

  for (const PackFileEntry &item : entries) {
    const auto add_res =
        writer.AddFileFromDisk(item.rel_path, Utf8(item.disk_path), item.align_4k, item.compress);
    if (!add_res) {
      std::cerr << "error: failed to stream '" << item.rel_path << "' into zip archive '"
                << output_zip.string() << "': " << add_res.error().message << "\n";
      return 1;
    }
  }

  const auto finish_res = writer.Finish();
  if (!finish_res) {
    std::cerr << "error: failed to finalize zip archive '" << output_zip.string()
              << "': " << finish_res.error().message << "\n";
    return 1;
  }

  std::cout << "OK: packed " << entries.size() << " files (" << stored_aligned_count
            << " stored+4K-aligned, " << deflated_count << " deflated) into " << output_zip.string()
            << "\n";
  return 0;
}

int Fail(const mosaic::Error &error) {
  std::cerr << "error: " << error.message << "\n";
  return 1;
}

int CmdReflectSpv(const fs::path &input_spv, const fs::path &output_json) {
  const auto bytes = mosaic::cook::ReadFileBytes(input_spv);
  if (!bytes) {
    return Fail(bytes.error());
  }
  const auto sidecar = mosaic::cook::ReflectSpirv(*bytes);
  if (!sidecar) {
    return Fail(sidecar.error());
  }
  if (auto written = mosaic::cook::WriteTextAtomic(output_json, *sidecar); !written) {
    return Fail(written.error());
  }
  std::cout << "OK: reflected " << input_spv.string() << " -> " << output_json.string() << "\n";
  return 0;
}

[[nodiscard]] std::string ResolveSlangcExecutable(const std::string &override_path) {
  if (!override_path.empty()) {
    return override_path;
  }
  if (const char *env_slangc = std::getenv("MOSAIC_SLANGC");
      env_slangc != nullptr && env_slangc[0] != '\0') {
    return env_slangc;
  }
  return "slangc";
}

/* Process takes UTF-8; these arguments are in the ANSI code page on Windows. */
[[nodiscard]] std::string ProcessText(const std::string &text) {
#ifdef _WIN32
  std::wstring wide(text.size(), L'\0');
  const int length = MultiByteToWideChar(CP_ACP, 0, text.data(), static_cast<int>(text.size()),
                                         wide.data(), static_cast<int>(wide.size()));
  wide.resize(static_cast<std::size_t>(length > 0 ? length : 0));
  return std::string(mosaic::PathArg(fs::path(wide)).Utf8());
#else
  return text;
#endif
}

/* Runs slangc and reports a failure to start or a non-zero exit. */
[[nodiscard]] bool RunSlangChecked(const std::vector<std::string> &args, const fs::path &input) {
  mosaic::platform::ProcessDesc desc{.program = ProcessText(args.front())};
  for (std::size_t i = 1; i < args.size(); ++i) {
    desc.args.push_back(ProcessText(args[i]));
  }
  auto slangc = mosaic::platform::Process::Start(desc);
  if (!slangc) {
    if (slangc.error().category == mosaic::ErrorCategory::FileNotFound) {
      std::cerr << "error: slangc executable not found ('" << args.front()
                << "'). Install Slang, add slangc to PATH, set MOSAIC_SLANGC, "
                   "or pass --slangc <path>.\n";
    } else {
      std::cerr << "error: " << slangc.error().message << "\n";
    }
    return false;
  }
  const i32 exit_code = slangc->Wait();
  if (exit_code == 0) {
    return true;
  }
  std::cerr << "error: slangc exited with status " << exit_code << " while processing '"
            << input.string() << "'\n";
  return false;
}

/* slangc's -reflection-json output must be a JSON object before it replaces dest. */
[[nodiscard]] mosaic::VoidResult PublishSlangReflection(const fs::path &temp,
                                                        const fs::path &dest) {
  const auto bytes = mosaic::cook::ReadFileBytes(temp);
  if (!bytes) {
    return std::unexpected(bytes.error());
  }
  const std::string_view text(reinterpret_cast<const char *>(bytes->data()), bytes->size());
  const nlohmann::json parsed = mosaic::detail::ParseBoundedJson(text);
  if (parsed.is_discarded() || !parsed.is_object()) {
    return std::unexpected(
        mosaic::Error{mosaic::ErrorCategory::ParseFailure,
                      "slangc emitted invalid reflection JSON for " + dest.string()});
  }
  return mosaic::cook::RenameOver(temp, dest);
}

[[nodiscard]] bool CheckShaderInputs(const fs::path &input,
                                     const std::vector<fs::path> &include_dirs) {
  std::error_code ec;
  if (!fs::is_regular_file(input, ec)) {
    std::cerr << "error: input Slang shader file not found: " << input.string() << "\n";
    return false;
  }
  for (const fs::path &inc_dir : include_dirs) {
    if (!fs::is_directory(inc_dir, ec)) {
      std::cerr << "error: include directory does not exist: " << inc_dir.string() << "\n";
      return false;
    }
  }
  return true;
}

void AppendIncludeDirs(std::vector<std::string> &args, const fs::path &input,
                       const std::vector<fs::path> &include_dirs) {
  if (input.has_parent_path()) {
    args.insert(args.end(), {"-I", input.parent_path().string()});
  }
  for (const fs::path &inc_dir : include_dirs) {
    args.insert(args.end(), {"-I", inc_dir.string()});
  }
}

int CmdReflectSlang(const mosaic::cook::ReflectSlangOptions &opts) {
  if (!CheckShaderInputs(opts.input_slang, opts.include_dirs)) {
    return 1;
  }
  if (auto dirs = mosaic::cook::CreateParentDirs(opts.output_json); !dirs) {
    return Fail(dirs.error());
  }

  std::error_code ec;
  const fs::path temp_dir = fs::temp_directory_path(ec);
  if (ec) {
    std::cerr << "error: failed to locate temp directory: " << ec.message() << "\n";
    return 1;
  }
  const mosaic::cook::ScopedFileCleanup temp_codegen{
      mosaic::cook::MakeSiblingTempPath(temp_dir / "mosaic_cook_slang", "codegen")};
  mosaic::cook::ScopedFileCleanup temp_reflect{
      mosaic::cook::MakeSiblingTempPath(opts.output_json, "reflect")};

  std::vector<std::string> args{ResolveSlangcExecutable(opts.slangc),
                                opts.input_slang.string(),
                                "-target",
                                opts.target,
                                "-reflection-json",
                                temp_reflect.path.string()};
  AppendIncludeDirs(args, opts.input_slang, opts.include_dirs);
  if (!opts.entry.empty()) {
    args.insert(args.end(), {"-entry", opts.entry});
  }
  if (!opts.stage.empty()) {
    args.insert(args.end(), {"-stage", opts.stage});
  }
  args.insert(args.end(), {"-o", temp_codegen.path.string()});

  if (!RunSlangChecked(args, opts.input_slang)) {
    return 1;
  }
  if (auto published = PublishSlangReflection(temp_reflect.path, opts.output_json); !published) {
    return Fail(published.error());
  }
  temp_reflect.path.clear();

  std::cout << "OK: reflected Slang shader '" << opts.input_slang.string()
            << "' (target=" << opts.target << ") -> " << opts.output_json.string() << "\n";
  return 0;
}

int CmdCookShader(const mosaic::cook::CookShaderOptions &opts) {
  if (!CheckShaderInputs(opts.input_slang, opts.include_dirs)) {
    return 1;
  }
  for (const fs::path *out :
       {&opts.output_path, &opts.reflect_json, &opts.slang_reflect_json, &opts.depfile}) {
    if (!out->empty()) {
      if (auto dirs = mosaic::cook::CreateParentDirs(*out); !dirs) {
        return Fail(dirs.error());
      }
    }
  }

  mosaic::cook::ScopedFileCleanup temp_out{
      mosaic::cook::MakeSiblingTempPath(opts.output_path, "shader")};
  mosaic::cook::ScopedFileCleanup temp_reflect{};
  mosaic::cook::ScopedFileCleanup temp_depfile{};

  std::vector<std::string> args{ResolveSlangcExecutable(opts.slangc), "-target", opts.target};
  if (opts.target == "spirv") {
    args.insert(args.end(), {"-profile", "spirv_1_6", "-DMOSAIC_TARGET_SPIRV=1",
                             "-fvk-use-entrypoint-name", "-fvk-use-scalar-layout"});
  } else if (opts.target == "dxil") {
    args.insert(args.end(), {"-profile", "sm_6_8", "-DMOSAIC_TARGET_DXIL=1"});
  } else if (opts.target == "metal") {
    args.push_back("-DMOSAIC_TARGET_METAL=1");
  } else {
    args.push_back("-DMOSAIC_TARGET_HLSL=1");
  }
  args.insert(args.end(), {"-warnings-disable", "39001,41012", "-matrix-layout-column-major",
                           opts.debug ? "-O0" : "-O3", opts.debug ? "-g" : "-g0"});
  AppendIncludeDirs(args, opts.input_slang, opts.include_dirs);
  args.push_back(opts.input_slang.string());
  if (!opts.entry.empty()) {
    args.insert(args.end(), {"-entry", opts.entry});
  }
  if (!opts.stage.empty()) {
    args.insert(args.end(), {"-stage", opts.stage});
  }
  if (!opts.slang_reflect_json.empty()) {
    temp_reflect.path = mosaic::cook::MakeSiblingTempPath(opts.slang_reflect_json, "reflect");
    args.insert(args.end(), {"-reflection-json", temp_reflect.path.string()});
  }
  if (!opts.depfile.empty()) {
    temp_depfile.path = mosaic::cook::MakeSiblingTempPath(opts.depfile, "slangc");
    args.insert(args.end(), {"-depfile", temp_depfile.path.string()});
  }
  args.insert(args.end(), {"-o", temp_out.path.string()});

  if (!RunSlangChecked(args, opts.input_slang)) {
    return 1;
  }

  const auto compiled = mosaic::cook::ReadFileBytes(temp_out.path);
  if (!compiled) {
    return Fail(compiled.error());
  }
  if (compiled->empty()) {
    std::cerr << "error: slangc produced an empty shader output for '" << opts.input_slang.string()
              << "'\n";
    return 1;
  }
  if (opts.target == "spirv") {
    u32 magic = 0u;
    for (std::size_t i = 0u; i < 4u && i < compiled->size(); ++i) {
      magic |= static_cast<u32>((*compiled)[i]) << (8u * i);
    }
    if (compiled->size() < 20u || (compiled->size() % 4u) != 0u || magic != kSpirvMagic) {
      std::cerr << "error: slangc did not produce a SPIR-V module for '"
                << opts.input_slang.string() << "'\n";
      return 1;
    }
  }

  /* Companion files first and the shader last, so a watcher that sees the new shader also sees
   * its sidecar. */
  if (!opts.depfile.empty()) {
    const auto raw = mosaic::cook::ReadFileBytes(temp_depfile.path);
    if (!raw) {
      return Fail(raw.error());
    }
    const auto deps = mosaic::cook::ParseDepfile(
        std::string_view(reinterpret_cast<const char *>(raw->data()), raw->size()));
    if (!deps) {
      return Fail(deps.error());
    }
    /* slangc names its temporary output as the target; the build system expects the final one. */
    if (auto written = mosaic::cook::WriteTextAtomic(
            opts.depfile, mosaic::cook::FormatDepfile(opts.output_path.string(), *deps));
        !written) {
      return Fail(written.error());
    }
  }
  if (!opts.slang_reflect_json.empty()) {
    if (auto published = PublishSlangReflection(temp_reflect.path, opts.slang_reflect_json);
        !published) {
      return Fail(published.error());
    }
    temp_reflect.path.clear();
  }
  if (!opts.reflect_json.empty()) {
    const auto sidecar = mosaic::cook::ReflectSpirv(*compiled);
    if (!sidecar) {
      return Fail(sidecar.error());
    }
    if (auto written = mosaic::cook::WriteTextAtomic(opts.reflect_json, *sidecar); !written) {
      return Fail(written.error());
    }
  }
  if (auto replaced = mosaic::cook::RenameOver(temp_out.path, opts.output_path); !replaced) {
    return Fail(replaced.error());
  }
  temp_out.path.clear();

  std::cout << "OK: cooked Slang shader '" << opts.input_slang.string()
            << "' (target=" << opts.target << ", " << compiled->size() << " bytes) -> "
            << opts.output_path.string() << "\n";
  return 0;
}

int CmdCookTexture(const mosaic::cook::CookTextureOptions &opts) {
  const auto src = mosaic::cook::ReadFileBytes(opts.input_image);
  if (!src) {
    return Fail(src.error());
  }
  const auto image = mosaic::assets::DecodeImageFromMemory(*src);
  if (!image) {
    return Fail(image.error());
  }
  const auto cooked = mosaic::cook::CookKtx2(*image, opts.format, opts.mipmaps);
  if (!cooked) {
    return Fail(cooked.error());
  }
  if (const auto verified = mosaic::assets::DecodeKtx2FromMemory(cooked->ktx2); !verified) {
    std::cerr << "error: generated KTX2 failed self-verification: " << verified.error().message
              << "\n";
    return 1;
  }
  if (auto written = mosaic::cook::WriteFileAtomic(opts.output_path, cooked->ktx2); !written) {
    return Fail(written.error());
  }

  std::cout << "OK: cooked " << image->width << "x" << image->height << " KTX2 texture (VkFormat "
            << static_cast<u32>(opts.format) << ", " << cooked->mip_count << " mips, "
            << cooked->payload_bytes << " payload bytes) -> " << opts.output_path.string() << "\n";
  return 0;
}

} /* namespace */

int main(int argc, char **argv) {
  if (argc < 2) {
    PrintUsage(std::cerr);
    return 1;
  }

  const std::string_view cmd = argv[1];
  if (cmd == "-h" || cmd == "--help") {
    PrintUsage(std::cout);
    return 0;
  }

  if (cmd == "validate-pack") {
    if (argc != 3) {
      std::cerr << "error: validate-pack requires <dir-or-zip>\n";
      PrintUsage(std::cerr);
      return 1;
    }
    return CmdValidatePack(fs::path(argv[2]));
  }

  if (cmd == "pack-zip") {
    if (argc != 4) {
      std::cerr << "error: pack-zip requires <input-dir> <output.zip>\n";
      PrintUsage(std::cerr);
      return 1;
    }
    return CmdPackZip(fs::path(argv[2]), fs::path(argv[3]));
  }

  if (cmd == "reflect-spv") {
    if (argc != 4) {
      std::cerr << "error: reflect-spv requires <input.spv> <output.spv.json>\n";
      PrintUsage(std::cerr);
      return 1;
    }
    return CmdReflectSpv(fs::path(argv[2]), fs::path(argv[3]));
  }

  const std::vector<std::string_view> rest(argv + 2, argv + argc);
  const auto usage_error = [](const mosaic::Error &error) {
    const int rc = Fail(error);
    PrintUsage(std::cerr);
    return rc;
  };
  if (cmd == "cook-mesh") {
    const auto done = mosaic::cook::RunCookMesh(rest);
    if (!done) {
      return Fail(done.error());
    }
    std::cout << "OK: " << *done << "\n";
    return 0;
  }
  if (cmd == "reflect-slang") {
    const auto opts = mosaic::cook::ParseReflectSlangArgs(rest);
    return opts ? CmdReflectSlang(*opts) : usage_error(opts.error());
  }
  if (cmd == "cook-shader") {
    const auto opts = mosaic::cook::ParseCookShaderArgs(rest);
    return opts ? CmdCookShader(*opts) : usage_error(opts.error());
  }
  if (cmd == "cook-texture") {
    const auto opts = mosaic::cook::ParseCookTextureArgs(rest);
    return opts ? CmdCookTexture(*opts) : usage_error(opts.error());
  }

  std::cerr << "error: unknown subcommand: " << cmd << "\n";
  PrintUsage(std::cerr);
  return 1;
}
