#include <doctest.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include <mosaic/assets/assets.hpp>
#include <mosaic/assets/mesh_loader.hpp>

namespace {

using mosaic::ErrorCategory;
using mosaic::assets::LoadAnimationClipsFromMemory;
using mosaic::assets::LoadMeshFromMemory;

constexpr u32 kU8 = 5121u;
constexpr u32 kU16 = 5123u;
constexpr u32 kF32 = 5126u;

/* Assembles the BIN chunk plus the matching bufferViews and accessors. */
struct GlbBuilder {
  std::vector<u8> bin;
  std::string views;
  std::string accessors;
  u32 count = 0u;

  u32 View(const void *data, size_t bytes) {
    while (bin.size() % 4u != 0u) {
      bin.push_back(0u);
    }
    const size_t offset = bin.size();
    const auto *first = static_cast<const u8 *>(data);
    bin.insert(bin.end(), first, first + bytes);
    views += (views.empty() ? "" : ",");
    views += R"({"buffer":0,"byteOffset":)" + std::to_string(offset) + R"(,"byteLength":)" +
             std::to_string(bytes) + "}";
    return count++;
  }

  template <typename T>
  u32 Add(const std::vector<T> &values, u32 component, const char *type, u32 components) {
    const u32 view = View(values.data(), values.size() * sizeof(T));
    accessors += (accessors.empty() ? "" : ",");
    accessors += R"({"bufferView":)" + std::to_string(view) + R"(,"componentType":)" +
                 std::to_string(component) + R"(,"count":)" +
                 std::to_string(values.size() / components) + R"(,"type":")" + type + R"("})";
    return view;
  }

  /* `body` supplies every top-level member except asset, buffers, bufferViews
     and accessors. */
  [[nodiscard]] std::string Json(const std::string &body,
                                 const std::string &buffer_uri = {}) const {
    std::string uri = buffer_uri.empty() ? "" : R"("uri":")" + buffer_uri + R"(",)";
    return R"({"asset":{"version":"2.0"},"buffers":[{)" + uri + R"("byteLength":)" +
           std::to_string(bin.size()) + R"(}],"bufferViews":[)" + views + R"(],"accessors":[)" +
           accessors + "]," + body + "}";
  }
};

void AppendU32(std::vector<u8> &out, u32 value) {
  for (u32 i = 0u; i < 4u; ++i) {
    out.push_back(static_cast<u8>(value >> (8u * i)));
  }
}

std::vector<u8> PackGlb(std::string json, std::vector<u8> bin) {
  while (json.size() % 4u != 0u) {
    json.push_back(' ');
  }
  while (bin.size() % 4u != 0u) {
    bin.push_back(0u);
  }
  std::vector<u8> out{'g', 'l', 'T', 'F'};
  AppendU32(out, 2u);
  AppendU32(out, static_cast<u32>(12u + 8u + json.size() + 8u + bin.size()));
  AppendU32(out, static_cast<u32>(json.size()));
  AppendU32(out, 0x4E4F534Au);
  out.insert(out.end(), json.begin(), json.end());
  AppendU32(out, static_cast<u32>(bin.size()));
  AppendU32(out, 0x004E4942u);
  out.insert(out.end(), bin.begin(), bin.end());
  return out;
}

/* Uncompressed 2x1 true-color TGA: a red and a green texel. */
std::vector<u8> TinyTga() {
  return {0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 0, 24, 0x20, 0, 0, 255, 0, 255, 0};
}

/* One triangle facing +Z with glTF (top-left origin) UVs and no normals. */
void AddTriangle(GlbBuilder &glb) {
  glb.Add<f32>({0, 0, 0, 1, 0, 0, 0, 1, 0}, kF32, "VEC3", 3u);
  glb.Add<f32>({0, 1, 1, 1, 0, 0}, kF32, "VEC2", 2u);
  glb.Add<u16>({0, 1, 2}, kU16, "SCALAR", 1u);
}

constexpr const char *kTrianglePrimitive =
    R"("meshes":[{"name":"tri","primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"indices":2}]}])";

std::string StaticBody(const std::string &node) {
  return R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[)" + node + "]," + kTrianglePrimitive;
}

std::vector<u8> StaticGlb(const std::string &node = R"({"name":"Crate","mesh":0})") {
  GlbBuilder glb;
  AddTriangle(glb);
  return PackGlb(glb.Json(StaticBody(node)), glb.bin);
}

/* Rig -> {mixamorig:Hips -> mixamorig:Spine, Body(mesh, skin)}. */
std::vector<u8> SkinnedGlb(u8 bad_joint = 0u) {
  GlbBuilder glb;
  AddTriangle(glb);
  glb.Add<u8>({0, 1, 0, 0, 1, 0, 0, 0, bad_joint, 0, 0, 0}, kU8, "VEC4", 4u); /* 3 */
  glb.Add<f32>({1, 1, 0, 0, 1, 0, 0, 0, 0.5f, 0, 0, 0}, kF32, "VEC4", 4u);    /* 4 */
  std::vector<f32> inverse_binds{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0,  0, 1,
                                 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -1, 0, 1};
  glb.Add<f32>(inverse_binds, kF32, "MAT4", 16u);     /* 5 */
  glb.Add<f32>({0.0f, 1.0f}, kF32, "SCALAR", 1u);     /* 6 */
  glb.Add<f32>({0, 0, 0, 0, 2, 0}, kF32, "VEC3", 3u); /* 7 */
  /* Cubic spline rotation: (in-tangent, value, out-tangent) per key. */
  glb.Add<f32>({9, 9, 9, 9, 0, 0, 0, 1, 9, 9, 9, 9, 9, 9, 9, 9, 0, 0, 1, 0, 9, 9, 9, 9}, kF32,
               "VEC4", 4u); /* 8 */
  const std::string body =
      R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[
          {"name":"Rig","scale":[2,2,2],"children":[1,3]},
          {"name":"mixamorig:Hips","translation":[0,1,0],"children":[2]},
          {"name":"mixamorig:Spine","translation":[0,1,0]},
          {"name":"Body","mesh":0,"skin":0}],
        "meshes":[{"name":"body","primitives":[{"attributes":
          {"POSITION":0,"TEXCOORD_0":1,"JOINTS_0":3,"WEIGHTS_0":4},"indices":2}]}],
        "skins":[{"joints":[1,2],"inverseBindMatrices":5}],
        "animations":[{"name":"walk","samplers":[
            {"input":6,"output":7},
            {"input":6,"output":8,"interpolation":"CUBICSPLINE"}],
          "channels":[
            {"sampler":0,"target":{"node":1,"path":"translation"}},
            {"sampler":1,"target":{"node":2,"path":"rotation"}}]}])";
  return PackGlb(glb.Json(body), glb.bin);
}

void WriteBytes(const std::filesystem::path &path, const std::vector<u8> &bytes) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char *>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

} /* namespace */

TEST_SUITE("GltfMeshLoader") {

  TEST_CASE("Static GLB bakes node transforms and keeps glTF winding and UVs") {
    const auto mesh =
        LoadMeshFromMemory(StaticGlb(R"({"name":"Crate","mesh":0,"translation":[10,0,0]})"));
    REQUIRE_MESSAGE(mesh.has_value(), mesh.error().message);
    REQUIRE(mesh->vertices.size() == 3u);
    CHECK(mesh->indices == std::vector<u32>{0u, 1u, 2u});
    CHECK(mesh->vertices[1].px == doctest::Approx(11.0f));
    CHECK(mesh->vertices[0].u == 0.0f);
    CHECK(mesh->vertices[0].v == 1.0f);
    /* Generated: +Z normal, +X tangent, bitangent along -dP/dv. */
    CHECK(mesh->vertices[0].nz == doctest::Approx(1.0f));
    CHECK(mesh->vertices[0].tx == doctest::Approx(1.0f));
    CHECK(mesh->vertices[0].tw == 1.0f);
    REQUIRE(mesh->submeshes.size() == 1u);
    CHECK(mesh->submeshes[0].name == "Crate");
    CHECK(mesh->submeshes[0].material_index == 0u);
    REQUIRE(mesh->materials.size() == 1u);
    CHECK(mesh->materials[0].metallic_factor == 1.0f);
    CHECK_FALSE(mesh->skeleton.has_value());
    CHECK(mesh->skin_weights.empty());
  }

  TEST_CASE("A mirrored node flips winding and tangent handedness") {
    const auto mesh =
        LoadMeshFromMemory(StaticGlb(R"({"name":"Mirror","mesh":0,"scale":[-1,1,1]})"));
    REQUIRE(mesh.has_value());
    CHECK(mesh->indices == std::vector<u32>{0u, 2u, 1u});
    CHECK(mesh->vertices[1].px == doctest::Approx(-1.0f));
    CHECK(mesh->vertices[0].nz == doctest::Approx(1.0f));
    CHECK(mesh->vertices[0].tx == doctest::Approx(-1.0f));
    CHECK(mesh->vertices[0].tw == -1.0f);
  }

  TEST_CASE("Embedded textures and material factors are decoded") {
    GlbBuilder glb;
    AddTriangle(glb);
    const std::vector<u8> tga = TinyTga();
    const u32 view = glb.View(tga.data(), tga.size());
    const std::string body =
        StaticBody(R"({"mesh":0})") + R"(,"images":[{"bufferView":)" + std::to_string(view) +
        R"(,"mimeType":"image/png"}],"textures":[{"source":0}],"materials":[{"name":"paint",
        "pbrMetallicRoughness":{"baseColorFactor":[0.5,0.25,1,1],"metallicFactor":0.25,
        "baseColorTexture":{"index":0}},"emissiveFactor":[1,0,0]}])";
    const auto mesh = LoadMeshFromMemory(PackGlb(glb.Json(body), glb.bin));
    REQUIRE_MESSAGE(mesh.has_value(), mesh.error().message);
    REQUIRE(mesh->materials.size() == 2u);
    const auto &paint = mesh->materials[0];
    CHECK(paint.name == "paint");
    CHECK(paint.base_color_factor[1] == 0.25f);
    CHECK(paint.metallic_factor == 0.25f);
    CHECK(paint.roughness_factor == 1.0f);
    CHECK(paint.emissive_factor[0] == 1.0f);
    CHECK(paint.albedo_texture_path == "*0");
    REQUIRE(paint.albedo_image.has_value());
    CHECK(paint.albedo_image->width == 2u);
    CHECK(paint.albedo_image->pixels[0] == 255u);
  }

  TEST_CASE("Skinned GLB yields a parent-first skeleton, weights and clips") {
    const auto mesh = LoadMeshFromMemory(SkinnedGlb());
    REQUIRE_MESSAGE(mesh.has_value(), mesh.error().message);
    REQUIRE(mesh->skeleton.has_value());
    const auto &skeleton = *mesh->skeleton;
    CHECK(skeleton.joint_names ==
          std::vector<std::string>{"Rig", "mixamorig:Hips", "mixamorig:Spine"});
    CHECK(skeleton.parent_indices == std::vector<i32>{-1, 0, 1});
    CHECK(skeleton.inverse_bind_matrices[2][3][1] == -1.0f);
    CHECK(skeleton.local_bind_poses[1][3][1] == 1.0f);
    CHECK(skeleton.global_inverse[0][0] == doctest::Approx(0.5f));

    /* Skinned vertices stay in bind space despite the scaled root. */
    CHECK(mesh->vertices[1].px == 1.0f);
    REQUIRE(mesh->skin_weights.size() == 3u);
    CHECK(mesh->skin_weights[0].joints[0] == 1u);
    CHECK(mesh->skin_weights[0].joints[1] == 2u);
    CHECK(mesh->skin_weights[0].weights[0] + mesh->skin_weights[0].weights[1] == 255);
    CHECK(mesh->skin_weights[2].weights[0] == 255u);
    CHECK(mesh->submeshes[0].name == "body");

    REQUIRE(mesh->clips.size() == 1u);
    const auto &clip = mesh->clips[0];
    CHECK(clip.name == "walk");
    CHECK(clip.duration == 1.0f);
    REQUIRE(clip.tracks.size() == 2u);
    CHECK(clip.tracks[0].joint_index == 1u);
    CHECK(clip.tracks[0].positions.back().y == 2.0f);
    CHECK(clip.tracks[1].joint_index == 2u);
    REQUIRE(clip.tracks[1].rotations.size() == 2u);
    CHECK(clip.tracks[1].rotations[0].w == 1.0f);
    CHECK(clip.tracks[1].rotations[1].z == 1.0f);
    /* The authored translation fills the property the clip does not animate. */
    REQUIRE(clip.tracks[1].positions.size() == 1u);
    CHECK(clip.tracks[1].positions[0].y == 1.0f);
  }

  TEST_CASE("LoadAnimationClipsFromMemory retargets by stripped joint name") {
    mosaic::assets::SkeletonAsset target;
    target.joint_names = {"other:Spine", "Hips"};
    target.parent_indices = {-1, 0};
    const auto clips = LoadAnimationClipsFromMemory(SkinnedGlb(), target);
    REQUIRE_MESSAGE(clips.has_value(), clips.error().message);
    REQUIRE(clips->size() == 1u);
    REQUIRE((*clips)[0].tracks.size() == 2u);
    CHECK((*clips)[0].tracks[0].joint_index == 1u);
    CHECK((*clips)[0].tracks[1].joint_index == 0u);

    target.joint_names = {"nothing", "matches"};
    CHECK_FALSE(LoadAnimationClipsFromMemory(SkinnedGlb(), target).has_value());
  }

  TEST_CASE("Out-of-range data is rejected with an Error") {
    const auto rejects = [](const std::vector<u8> &bytes) {
      const auto mesh = LoadMeshFromMemory(bytes);
      return !mesh.has_value() && !mesh.error().message.empty();
    };
    const auto with_json = [&](std::string_view from, std::string_view to) {
      GlbBuilder glb;
      AddTriangle(glb);
      std::string json = glb.Json(StaticBody(R"({"mesh":0})"));
      const size_t at = json.find(from);
      REQUIRE(at != std::string::npos);
      json.replace(at, from.size(), to);
      return PackGlb(json, glb.bin);
    };

    CHECK(rejects(with_json(R"("count":3,"type":"VEC3")", R"("count":4000,"type":"VEC3")")));
    CHECK(rejects(
        with_json(R"("count":3,"type":"VEC3")", R"("count":6148914691236517206,"type":"VEC3")")));
    CHECK(rejects(
        with_json(R"("bufferView":0,)", R"("bufferView":0,"byteOffset":18446744073709551612,)")));
    CHECK(rejects(with_json(R"("bufferView":0,)", R"("bufferView":0,"byteOffset":1,)")));
    CHECK(rejects(with_json(R"("byteLength":36})", R"("byteLength":36000})")));
    CHECK(rejects(with_json(R"("bufferView":0,)", R"("bufferView":9,)")));
    /* Sparse indices beyond the buffer. */
    CHECK(rejects(
        with_json(R"("bufferView":0,)",
                  R"("bufferView":0,"sparse":{"count":1,"indices":{"bufferView":2,"byteOffset":4096,
           "componentType":5123},"values":{"bufferView":0}},)")));
    CHECK(rejects(with_json(R"({"mesh":0})", R"({"mesh":0,"children":[0]})")));
    CHECK(rejects(with_json(R"("scene":0,)",
                            R"("scene":0,"extensionsRequired":["KHR_draco_mesh_compression"],)")));

    GlbBuilder bad_index;
    AddTriangle(bad_index);
    const u16 out_of_range = 3u;
    std::memcpy(bad_index.bin.data() + bad_index.bin.size() - sizeof(u16), &out_of_range,
                sizeof(u16));
    CHECK(rejects(PackGlb(bad_index.Json(StaticBody(R"({"mesh":0})")), bad_index.bin)));

    GlbBuilder not_finite;
    AddTriangle(not_finite);
    const f32 nan = std::numeric_limits<f32>::quiet_NaN();
    std::memcpy(not_finite.bin.data(), &nan, sizeof(nan));
    CHECK(rejects(PackGlb(not_finite.Json(StaticBody(R"({"mesh":0})")), not_finite.bin)));

    CHECK(rejects(SkinnedGlb(7u)));
  }

  TEST_CASE("Truncated and bit-flipped GLB files never crash") {
    const std::vector<u8> good = SkinnedGlb();
    for (size_t length = 0u; length < good.size(); ++length) {
      const std::vector<u8> cut(good.begin(), good.begin() + static_cast<std::ptrdiff_t>(length));
      CHECK_FALSE(LoadMeshFromMemory(cut).has_value());
    }
    /* Mutations may still be valid; the loader only has to stay in bounds. */
    u32 rejected = 0u;
    for (size_t i = 0u; i < good.size(); ++i) {
      for (const u8 mask : {u8{0x01}, u8{0x10}, u8{0x80}}) {
        std::vector<u8> mutated = good;
        mutated[i] ^= mask;
        rejected += LoadMeshFromMemory(mutated).has_value() ? 0u : 1u;
      }
    }
    CHECK(rejected > 0u);
  }

  TEST_CASE("External glTF URIs resolve inside the asset root only") {
    const auto root = std::filesystem::temp_directory_path() / "mosaic_gltf_uri";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root / "pack" / "models");
    std::filesystem::create_directories(root / "pack" / "textures");

    GlbBuilder glb;
    AddTriangle(glb);
    const auto write_model = [&](const std::string &buffer_uri, const std::string &image_uri) {
      const std::string body = StaticBody(R"({"mesh":0})") + R"(,"images":[{"uri":")" + image_uri +
                               R"("}],"textures":[{"source":0}],"materials":[{
                               "pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}])";
      const std::string json = glb.Json(body, buffer_uri);
      WriteBytes(root / "pack" / "models" / "tri.gltf", {json.begin(), json.end()});
    };
    WriteBytes(root / "pack" / "models" / "tri data.bin", glb.bin);
    WriteBytes(root / "pack" / "textures" / "paint.tga", TinyTga());
    WriteBytes(root / "secret.bin", glb.bin);

    mosaic::Assets assets;
    REQUIRE(assets.MountDirectory("test", (root / "pack").string()).has_value());

    write_model("tri%20data.bin", "../textures/paint.tga");
    const auto mesh = mosaic::assets::LoadMesh(assets, "models/tri.gltf");
    REQUIRE_MESSAGE(mesh.has_value(), mesh.error().message);
    CHECK(mesh->vertices.size() == 3u);
    CHECK(mesh->materials[0].albedo_texture_path == "../textures/paint.tga");
    CHECK(mesh->materials[0].albedo_image.has_value());

    const std::string model_path = (root / "pack" / "models" / "tri.gltf").string();
    write_model("tri%20data.bin", "missing.tga");
    const auto from_file = mosaic::assets::LoadMeshFromFile(model_path);
    REQUIRE_MESSAGE(from_file.has_value(), from_file.error().message);
    CHECK_FALSE(from_file->materials[0].albedo_image.has_value());

    const std::string json = glb.Json(StaticBody(R"({"mesh":0})"), "tri%20data.bin");
    CHECK_FALSE(LoadMeshFromMemory(std::vector<u8>(json.begin(), json.end()), "gltf").has_value());

    for (const char *escape : {"../../secret.bin", "%2e%2e/%2e%2e/secret.bin", "/secret.bin",
                               "file:secret.bin", "..\\\\..\\\\secret.bin"}) {
      CAPTURE(escape);
      write_model(escape, "../textures/paint.tga");
      const auto escaped = mosaic::assets::LoadMesh(assets, "models/tri.gltf");
      REQUIRE_FALSE(escaped.has_value());
      CHECK(escaped.error().category == ErrorCategory::InvalidArgument);
    }
    write_model("tri%20data.bin", "../../secret.bin");
    CHECK_FALSE(mosaic::assets::LoadMesh(assets, "models/tri.gltf").has_value());
    /* From a plain file the model's own directory is the root. */
    write_model("tri%20data.bin", "../textures/paint.tga");
    CHECK_FALSE(mosaic::assets::LoadMeshFromFile(model_path).has_value());

    /* NUL-bearing buffer URIs (%00 and \u0000) must be rejected. */
    for (const char *nul_uri : {"tri%00data.bin", "tri\\u0000data.bin"}) {
      CAPTURE(nul_uri);
      write_model(nul_uri, "../textures/paint.tga");
      CHECK_FALSE(mosaic::assets::LoadMesh(assets, "models/tri.gltf").has_value());
    }

    /* Duplicate external buffer URIs reuse the cached buffer cleanly. */
    {
      std::string dup_json = glb.Json(StaticBody(R"({"mesh":0})"), "tri%20data.bin");
      const std::string single_buf = R"("buffers":[{"uri":"tri%20data.bin","byteLength":)" +
                                     std::to_string(glb.bin.size()) + R"(}])";
      const std::string double_buf =
          R"("buffers":[{"uri":"tri%20data.bin","byteLength":)" + std::to_string(glb.bin.size()) +
          R"(},{"uri":"tri%20data.bin","byteLength":)" + std::to_string(glb.bin.size()) + R"(}])";
      const size_t pos = dup_json.find(single_buf);
      REQUIRE(pos != std::string::npos);
      dup_json.replace(pos, single_buf.size(), double_buf);
      WriteBytes(root / "pack" / "models" / "dup.gltf", {dup_json.begin(), dup_json.end()});
      const auto dup_mesh = mosaic::assets::LoadMesh(assets, "models/dup.gltf");
      REQUIRE_MESSAGE(dup_mesh.has_value(), dup_mesh.error().message);
      CHECK(dup_mesh->vertices.size() == 3u);
    }

    std::filesystem::remove_all(root);
  }

} /* TEST_SUITE("GltfMeshLoader") */
