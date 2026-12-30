#include <doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <mosaic/assets/assets.hpp>
#include <mosaic/assets/mesh_loader.hpp>
#include <mosaic/assets/texture_loader.hpp>
#include <mosaic/base/json.hpp>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include "cook_args.hpp"
#include "depfile.hpp"
#include "file_io.hpp"
#include "ktx2_writer.hpp"
#include "mesh_cook.hpp"
#include "spirv_reflect.hpp"

#if defined(MOSAIC_ENABLE_GFX)
#include <mosaic/gfx/staging_uploader.hpp>
#include <mosaic/gfx/texture_utils.hpp>
#include <mosaic/rhi/rhi_device.hpp>
#endif

namespace {

using namespace mosaic;
using cook::Ktx2Format;

[[nodiscard]] u32 Le32(std::span<const u8> bytes, std::size_t offset) {
  u32 v = 0u;
  for (std::size_t i = 0u; i < 4u; ++i) {
    v |= static_cast<u32>(bytes[offset + i]) << (8u * i);
  }
  return v;
}

[[nodiscard]] u64 Le64(std::span<const u8> bytes, std::size_t offset) {
  return Le32(bytes, offset) | (static_cast<u64>(Le32(bytes, offset + 4u)) << 32u);
}

void PutLe32(std::vector<u8> &bytes, std::size_t offset, u32 v) {
  for (std::size_t i = 0u; i < 4u; ++i) {
    bytes[offset + i] = static_cast<u8>(v >> (8u * i));
  }
}

[[nodiscard]] assets::DecodedImage Checker(u32 width, u32 height) {
  assets::DecodedImage image{};
  image.width = width;
  image.height = height;
  image.channels = 4u;
  for (u32 y = 0u; y < height; ++y) {
    for (u32 x = 0u; x < width; ++x) {
      const u8 v = ((x + y) % 2u == 0u) ? 0u : 255u;
      image.pixels.insert(image.pixels.end(), {v, v, v, 255u});
    }
  }
  return image;
}

struct ScopedCookDir {
  std::filesystem::path path;

  ScopedCookDir() {
    static std::atomic<u32> counter{0u};
    std::error_code ec;
    path = std::filesystem::temp_directory_path(ec) /
           ("mosaic_cook_test_" + std::to_string(counter.fetch_add(1u)));
    std::filesystem::remove_all(path, ec);
    std::filesystem::create_directories(path, ec);
  }
  ScopedCookDir(const ScopedCookDir &) = delete;
  ScopedCookDir &operator=(const ScopedCookDir &) = delete;
  ~ScopedCookDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

/* Appends one SPIR-V instruction. */
void Op(std::vector<u32> &words, u32 opcode, std::initializer_list<u32> operands) {
  words.push_back((static_cast<u32>(operands.size() + 1u) << 16u) | opcode);
  words.insert(words.end(), operands.begin(), operands.end());
}

void OpName(std::vector<u32> &words, u32 target, std::string_view name) {
  std::vector<u32> literal(name.size() / 4u + 1u, 0u);
  std::memcpy(literal.data(), name.data(), name.size());
  words.push_back((static_cast<u32>(literal.size() + 2u) << 16u) | 5u);
  words.push_back(target);
  words.insert(words.end(), literal.begin(), literal.end());
}

[[nodiscard]] std::vector<std::string_view> Args(std::initializer_list<std::string_view> list) {
  return {list};
}

[[nodiscard]] bool NearMat(const glm::mat4 &a, const glm::mat4 &b) {
  for (int c = 0; c < 4; ++c) {
    for (int r = 0; r < 4; ++r) {
      if (std::abs(a[c][r] - b[c][r]) > 2e-3f) {
        return false;
      }
    }
  }
  return true;
}

/* Linear keys held at both ends. */
template <typename T, typename Mix>
[[nodiscard]] T KeyAt(const std::vector<f32> &times, const std::vector<T> &values, f32 time,
                      const T &bind, Mix mix) {
  if (times.empty()) {
    return bind;
  }
  if (time <= times.front()) {
    return values.front();
  }
  for (std::size_t i = 1u; i < times.size(); ++i) {
    if (time <= times[i]) {
      return mix(values[i - 1u], values[i], (time - times[i - 1u]) / (times[i] - times[i - 1u]));
    }
  }
  return values.back();
}

[[nodiscard]] std::vector<glm::mat4> PoseAt(const assets::SkeletonAsset &skeleton,
                                            const assets::AnimationClip &clip, f32 time) {
  std::vector<assets::BindTrs> pose = skeleton.EnsureBindTrsCache();
  const auto lerp = [](const glm::vec3 &a, const glm::vec3 &b, f32 t) { return glm::mix(a, b, t); };
  const auto slerp = [](const glm::quat &a, const glm::quat &b, f32 t) {
    return glm::slerp(a, b, t);
  };
  for (const assets::JointTrack &track : clip.tracks) {
    assets::BindTrs &joint = pose[track.joint_index];
    joint.t = KeyAt(track.pos_times, track.positions, time, joint.t, lerp);
    joint.r = KeyAt(track.rot_times, track.rotations, time, joint.r, slerp);
    joint.s = KeyAt(track.scl_times, track.scales, time, joint.s, lerp);
  }
  std::vector<glm::mat4> out;
  for (const assets::BindTrs &joint : pose) {
    out.push_back(glm::translate(glm::mat4(1.0f), joint.t) * glm::mat4_cast(joint.r) *
                  glm::scale(glm::mat4(1.0f), joint.s));
  }
  return out;
}

void CheckSameSkeleton(const assets::SkeletonAsset &source, const assets::SkeletonAsset &cooked) {
  REQUIRE(cooked.joint_names == source.joint_names);
  REQUIRE(cooked.parent_indices == source.parent_indices);
  CHECK(NearMat(cooked.global_inverse, source.global_inverse));
  for (u32 j = 0u; j < source.JointCount(); ++j) {
    CAPTURE(source.joint_names[j]);
    CHECK(NearMat(cooked.local_bind_poses[j], source.local_bind_poses[j]));
  }
}

void CheckSamePoses(const assets::SkeletonAsset &skeleton,
                    const std::vector<assets::AnimationClip> &source,
                    const std::vector<assets::AnimationClip> &cooked) {
  std::size_t next = 0u;
  for (const assets::AnimationClip &clip : source) {
    if (clip.tracks.empty()) {
      continue;
    }
    REQUIRE(next < cooked.size());
    const assets::AnimationClip &other = cooked[next++];
    CHECK(other.name == clip.name);
    CHECK(std::abs(other.duration - clip.duration) < 1e-4f);
    for (const f32 fraction : {0.0f, 0.23f, 0.5f, 0.77f, 1.0f}) {
      const f32 time = clip.duration * fraction;
      const auto expected = PoseAt(skeleton, clip, time);
      const auto actual = PoseAt(skeleton, other, time);
      u32 wrong = 0u;
      for (std::size_t j = 0u; j < expected.size(); ++j) {
        wrong += NearMat(actual[j], expected[j]) ? 0u : 1u;
      }
      CAPTURE(time);
      CHECK(wrong == 0u);
    }
  }
  CHECK(next == cooked.size());
}

/* Influences by joint; the cooker binds an unweighted vertex to joint 0. */
[[nodiscard]] std::map<u16, u32> Influences(const assets::MeshSkinWeight &skin) {
  std::map<u16, u32> out;
  for (std::size_t c = 0u; c < 4u; ++c) {
    if (skin.weights[c] != 0u) {
      out[skin.joints[c]] += skin.weights[c];
    }
  }
  if (out.empty()) {
    out[0u] = 255u;
  }
  return out;
}

/* Compared corner by corner: the loader drops unreferenced vertices. */
void CheckSameMesh(const assets::LoadedMesh &source, const assets::LoadedMesh &cooked) {
  REQUIRE(cooked.indices.size() == source.indices.size());
  REQUIRE(cooked.submeshes.size() == source.submeshes.size());
  REQUIRE(cooked.skin_weights.empty() == source.skin_weights.empty());
  u32 wrong_vertices = 0u;
  u32 wrong_weights = 0u;
  for (std::size_t i = 0u; i < source.indices.size(); ++i) {
    const assets::MeshVertex &a = source.vertices[source.indices[i]];
    const assets::MeshVertex &b = cooked.vertices[cooked.indices[i]];
    bool same = std::abs(a.px - b.px) < 1e-3f && std::abs(a.py - b.py) < 1e-3f &&
                std::abs(a.pz - b.pz) < 1e-3f && std::abs(a.nx - b.nx) < 1e-3f &&
                std::abs(a.ny - b.ny) < 1e-3f && std::abs(a.nz - b.nz) < 1e-3f &&
                std::abs(a.u - b.u) < 1e-5f && std::abs(a.v - b.v) < 1e-5f;
    if (a.tx != 0.0f || a.ty != 0.0f || a.tz != 0.0f) {
      same = same && std::abs(a.tx - b.tx) < 1e-3f && std::abs(a.ty - b.ty) < 1e-3f &&
             std::abs(a.tz - b.tz) < 1e-3f && a.tw == b.tw;
    }
    wrong_vertices += same ? 0u : 1u;
    if (!source.skin_weights.empty()) {
      wrong_weights += Influences(source.skin_weights[source.indices[i]]) ==
                               Influences(cooked.skin_weights[cooked.indices[i]])
                           ? 0u
                           : 1u;
    }
  }
  CHECK(wrong_vertices == 0u);
  CHECK(wrong_weights == 0u);
  for (std::size_t s = 0u; s < source.submeshes.size(); ++s) {
    CHECK(cooked.submeshes[s].name == source.submeshes[s].name);
    CHECK(cooked.submeshes[s].first_index == source.submeshes[s].first_index);
    CHECK(cooked.submeshes[s].index_count == source.submeshes[s].index_count);
    CHECK(cooked.submeshes[s].material_index == source.submeshes[s].material_index);
  }
  REQUIRE(cooked.materials.size() >= source.materials.size());
  for (std::size_t m = 0u; m < source.materials.size(); ++m) {
    const assets::ImportedMaterial &a = source.materials[m];
    const assets::ImportedMaterial &b = cooked.materials[m];
    CHECK(b.name == a.name);
    CHECK(std::abs(b.metallic_factor - a.metallic_factor) < 1e-5f);
    CHECK(std::abs(b.roughness_factor - a.roughness_factor) < 1e-5f);
    for (std::size_t c = 0u; c < 4u; ++c) {
      CHECK(std::abs(b.base_color_factor[c] - std::clamp(a.base_color_factor[c], 0.0f, 1.0f)) <
            1e-5f);
    }
    CHECK(b.albedo_image.has_value() == a.albedo_image.has_value());
    CHECK(b.normal_image.has_value() == a.normal_image.has_value());
    CHECK(b.orm_image.has_value() == a.orm_image.has_value());
    if (a.albedo_image && b.albedo_image) {
      CHECK((b.albedo_image->pixels == a.albedo_image->pixels));
    }
  }
}

/* A skinned quad in two submeshes, with one clip that ends before its duration and one with a key
 * past it. */
[[nodiscard]] assets::LoadedMesh SkinnedQuad() {
  assets::LoadedMesh mesh;
  for (u32 i = 0u; i < 4u; ++i) {
    assets::MeshVertex v;
    v.px = static_cast<f32>(i % 2u);
    v.py = static_cast<f32>(i / 2u);
    v.nz = 1.0f;
    v.u = v.px;
    v.v = 1.0f - v.py;
    v.tx = 1.0f;
    mesh.vertices.push_back(v);
  }
  mesh.indices = {0u, 1u, 2u, 2u, 1u, 3u};
  mesh.submeshes = {{"low", 0u, 3u, 0u}, {"high", 3u, 3u, 1u}};
  mesh.skin_weights = {{{0u, 0u, 0u, 0u}, {255u, 0u, 0u, 0u}},
                       {{1u, 0u, 0u, 0u}, {178u, 77u, 0u, 0u}},
                       {{1u, 0u, 0u, 0u}, {255u, 0u, 0u, 0u}},
                       {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}}};

  assets::SkeletonAsset skeleton;
  skeleton.joint_names = {"root", "mixamorig:Tip"};
  skeleton.parent_indices = {-1, 0};
  const glm::mat4 root = glm::scale(glm::mat4(1.0f), glm::vec3(2.0f));
  const glm::mat4 tip = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 1.0f, 0.0f)) *
                        glm::mat4_cast(glm::angleAxis(0.5f, glm::vec3(1.0f, 0.0f, 0.0f)));
  skeleton.local_bind_poses = {root, tip};
  skeleton.inverse_bind_matrices = {glm::inverse(root), glm::inverse(root * tip)};
  skeleton.global_inverse = glm::inverse(root);
  mesh.skeleton = std::move(skeleton);

  assets::AnimationClip held;
  held.name = "Held";
  held.duration = 1.0f;
  assets::JointTrack turn;
  turn.joint_index = 1u;
  turn.rot_times = {0.0f, 0.5f};
  turn.rotations = {glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
                    glm::angleAxis(1.0f, glm::vec3(0.0f, 0.0f, 1.0f))};
  held.tracks = {turn};
  assets::AnimationClip cut = held;
  cut.name = "Cut";
  cut.tracks[0].pos_times = {0.0f, 1.5f};
  cut.tracks[0].positions = {glm::vec3(0.0f), glm::vec3(3.0f, 0.0f, 0.0f)};
  mesh.clips = {held, cut};

  assets::DecodedImage image = Checker(2u, 2u);
  mesh.materials.resize(2u);
  mesh.materials[0].name = "painted";
  mesh.materials[0].albedo_image = image;
  mesh.materials[1].name = "plain";
  mesh.materials[1].base_color_factor = {0.25f, 0.5f, 0.75f, 1.0f};
  mesh.materials[1].orm_image = std::move(image);
  return mesh;
}

[[nodiscard]] std::string MixamoFixture(std::string_view file) {
  return (std::filesystem::path(MOSAIC_TEST_SOURCE_ROOT) / "tests" / "data" / "mixamo" / file)
      .string();
}

} /* namespace */

TEST_SUITE("MosaicCook") {

  TEST_CASE("KTX2 writer emits the basic Data Format Descriptor of every format") {
    struct Expected {
      Ktx2Format format;
      u32 model;
      u32 transfer;
      u32 block_bytes;
      u32 samples;
    };
    const std::array<Expected, 4> cases = {{
        {Ktx2Format::Bc4Unorm, 131u, 1u, 8u, 1u},
        {Ktx2Format::Bc5Unorm, 132u, 1u, 16u, 2u},
        {Ktx2Format::Bc7Unorm, 134u, 1u, 16u, 1u},
        {Ktx2Format::Bc7Srgb, 134u, 2u, 16u, 1u},
    }};
    for (const Expected &e : cases) {
      CAPTURE(static_cast<u32>(e.format));
      const auto cooked = cook::CookKtx2(Checker(4u, 4u), e.format, false);
      REQUIRE(cooked.has_value());
      const std::vector<u8> &file = cooked->ktx2;

      CHECK(Le32(file, 12u) == static_cast<u32>(e.format));
      CHECK(Le32(file, 16u) == 1u); /* typeSize */
      const u32 dfd = Le32(file, 48u);
      const u32 length = 4u + 24u + 16u * e.samples;
      CHECK(dfd == 80u + 24u);
      CHECK(Le32(file, 52u) == length);
      CHECK(Le32(file, dfd) == length);
      CHECK(Le32(file, dfd + 4u) == 0u);
      CHECK(Le32(file, dfd + 8u) == (2u | ((length - 4u) << 16u)));
      CHECK(Le32(file, dfd + 12u) == (e.model | (1u << 8u) | (e.transfer << 16u)));
      CHECK(Le32(file, dfd + 16u) == 0x0303u);
      CHECK(Le32(file, dfd + 20u) == e.block_bytes);
      CHECK(Le32(file, dfd + 24u) == 0u);
      const u32 bits = e.block_bytes * 8u / e.samples;
      for (u32 s = 0u; s < e.samples; ++s) {
        const u32 sample = dfd + 28u + 16u * s;
        CHECK(Le32(file, sample) == ((s * bits) | ((bits - 1u) << 16u) | (s << 24u)));
        CHECK(Le32(file, sample + 4u) == 0u);
        CHECK(Le32(file, sample + 8u) == 0u);
        CHECK(Le32(file, sample + 12u) == 0xFFFFFFFFu);
      }

      /* KTXwriter entry follows the descriptor; no supercompression data. */
      const u32 kvd = Le32(file, 56u);
      CHECK(kvd == dfd + length);
      CHECK(Le32(file, 60u) == 28u);
      CHECK(Le32(file, kvd) == 22u);
      CHECK(std::string_view(reinterpret_cast<const char *>(file.data() + kvd + 4u), 21u) ==
            std::string_view("KTXwriter\0mosaic-cook", 21u));
      CHECK(Le64(file, 64u) == 0u);
      CHECK(Le64(file, 72u) == 0u);
    }
  }

  TEST_CASE("KTX2 round trip keeps the mip chain, level order and alignment") {
    for (const Ktx2Format format : {Ktx2Format::Bc4Unorm, Ktx2Format::Bc7Srgb}) {
      CAPTURE(static_cast<u32>(format));
      const u64 block = format == Ktx2Format::Bc4Unorm ? 8u : 16u;
      const auto cooked = cook::CookKtx2(Checker(20u, 12u), format, true);
      REQUIRE(cooked.has_value());
      CHECK(cooked->mip_count == 5u);

      const auto decoded = assets::DecodeKtx2FromMemory(cooked->ktx2);
      REQUIRE(decoded.has_value());
      CHECK(decoded->width == 20u);
      CHECK(decoded->height == 12u);
      REQUIRE(decoded->mips.size() == 5u);

      u64 previous_end = Le32(cooked->ktx2, 56u) + Le32(cooked->ktx2, 60u);
      for (u32 level = 5u; level-- > 0u;) {
        const u64 offset = Le64(cooked->ktx2, 80u + 24u * level);
        const u64 length = Le64(cooked->ktx2, 80u + 24u * level + 8u);
        CHECK(offset % block == 0u);
        CHECK(offset >= previous_end);
        CHECK(offset - previous_end < block);
        CHECK(length == decoded->mips[level].data.size());
        CHECK(length == Le64(cooked->ktx2, 80u + 24u * level + 16u));
        previous_end = offset + length;
      }
      CHECK(previous_end == cooked->ktx2.size());
    }
  }

  TEST_CASE("Cooked sRGB mips are filtered in linear space") {
    const auto solid_block = [](u8 value) {
      assets::DecodedImage image{};
      image.width = 1u;
      image.height = 1u;
      image.channels = 4u;
      image.pixels = {value, value, value, 255u};
      const auto cooked = cook::CookKtx2(image, Ktx2Format::Bc7Srgb, false);
      REQUIRE(cooked.has_value());
      return assets::DecodeKtx2FromMemory(cooked->ktx2)->mips.at(0).data;
    };
    const auto last_mip = [](Ktx2Format format) {
      const auto cooked = cook::CookKtx2(Checker(2u, 2u), format, true);
      REQUIRE(cooked.has_value());
      return assets::DecodeKtx2FromMemory(cooked->ktx2)->mips.at(1).data;
    };
    /* Half of white in linear light is 188 in sRGB, and 128 when averaging encoded bytes. */
    CHECK(last_mip(Ktx2Format::Bc7Srgb) == solid_block(188u));
    CHECK(last_mip(Ktx2Format::Bc7Unorm) == solid_block(128u));
  }

  TEST_CASE("KTX2 reader rejects malformed containers") {
    const auto cooked = cook::CookKtx2(Checker(8u, 8u), Ktx2Format::Bc7Srgb, true);
    REQUIRE(cooked.has_value());
    const std::vector<u8> &good = cooked->ktx2;
    REQUIRE(assets::DecodeKtx2FromMemory(good).has_value());
    const u32 dfd = Le32(good, 48u);
    const u32 level0 = static_cast<u32>(Le64(good, 80u));
    const u32 level1 = static_cast<u32>(Le64(good, 104u));

    struct Corruption {
      const char *what;
      std::size_t offset;
      u32 value;
    };
    const std::array<Corruption, 17> corruptions = {{
        {"typeSize", 16u, 4u},
        {"zero width", 20u, 0u},
        {"face count", 36u, 2u},
        {"too many levels", 40u, 9u},
        {"no descriptor", 52u, 0u},
        {"descriptor offset", 48u, dfd + 4u},
        {"descriptor total size", dfd, 48u},
        {"descriptor block size", dfd + 8u, 2u | (400u << 16u)},
        {"color model", dfd + 12u, 131u | (1u << 8u) | (2u << 16u)},
        {"linear transfer on sRGB", dfd + 12u, 134u | (1u << 8u) | (1u << 16u)},
        {"block extent", dfd + 16u, 0u},
        {"bytes per block", dfd + 20u, 8u},
        {"key/value length", 60u, 0xFFFFFFF0u},
        {"supercompression data", 72u, 16u},
        {"misaligned level", 80u, level0 + 8u},
        {"overlapping levels", 80u, level1},
        {"short level", 88u, 16u},
    }};
    for (const Corruption &c : corruptions) {
      CAPTURE(c.what);
      std::vector<u8> bad = good;
      PutLe32(bad, c.offset, c.value);
      CHECK_FALSE(assets::DecodeKtx2FromMemory(bad).has_value());
    }

    for (const std::size_t size :
         {std::size_t{0u}, std::size_t{79u}, std::size_t{120u}, good.size() - 1u}) {
      CAPTURE(size);
      CHECK_FALSE(assets::DecodeKtx2FromMemory(std::span<const u8>(good.data(), size)).has_value());
    }
  }

  TEST_CASE("EncodeKtx2 rejects levels that do not match their extent") {
    const std::array<std::vector<u8>, 1> short_level = {std::vector<u8>(8u, 0u)};
    CHECK_FALSE(cook::EncodeKtx2(Ktx2Format::Bc7Unorm, 4u, 4u, short_level).has_value());
    CHECK_FALSE(cook::EncodeKtx2(Ktx2Format::Bc7Unorm, 4u, 4u, {}).has_value());
    CHECK_FALSE(cook::EncodeKtx2(Ktx2Format::Bc4Unorm, 0u, 4u, short_level).has_value());
  }

  TEST_CASE("cook-shader and cook-texture argument parsing") {
    const auto shader = cook::ParseCookShaderArgs(
        Args({"a.slang", "out.dxil", "--target", "dxil", "--stage", "hull", "--entry", "hullMain",
              "--include", "x", "--include", "y", "--depfile", "a.d", "--slang-reflect", "a.json",
              "--debug"}));
    REQUIRE(shader.has_value());
    CHECK(shader->target == "dxil");
    CHECK(shader->stage == "hull");
    CHECK(shader->entry == "hullMain");
    CHECK(shader->include_dirs.size() == 2u);
    CHECK(shader->depfile == "a.d");
    CHECK(shader->slang_reflect_json == "a.json");
    CHECK(shader->debug);

    CHECK(cook::ParseCookShaderArgs(Args({"a", "b", "--stage", "domain"})).has_value());
    CHECK_FALSE(cook::ParseCookShaderArgs(Args({"a"})).has_value());
    CHECK_FALSE(cook::ParseCookShaderArgs(Args({"a", "b", "--stage", "geometry"})).has_value());
    CHECK_FALSE(cook::ParseCookShaderArgs(Args({"a", "b", "--target", "glsl"})).has_value());
    CHECK_FALSE(cook::ParseCookShaderArgs(Args({"a", "b", "--depfile"})).has_value());
    CHECK_FALSE(cook::ParseCookShaderArgs(Args({"a", "b", "--bogus"})).has_value());
    CHECK_FALSE(cook::ParseCookShaderArgs(Args({"a", "b", "--target", "dxil", "--reflect", "c"}))
                    .has_value());

    const auto reflect =
        cook::ParseReflectSlangArgs(Args({"a.slang", "a.json", "--include", "inc"}));
    REQUIRE(reflect.has_value());
    CHECK(reflect->include_dirs.size() == 1u);

    const auto texture =
        cook::ParseCookTextureArgs(Args({"a.png", "a.ktx2", "--bc7", "--mipmaps"}));
    REQUIRE(texture.has_value());
    CHECK(texture->format == Ktx2Format::Bc7Srgb);
    CHECK(texture->mipmaps);
    CHECK(cook::ParseCookTextureArgs(Args({"a", "b", "--linear"}))->format == Ktx2Format::Bc7Unorm);
    CHECK(cook::ParseCookTextureArgs(Args({"a", "b", "--bc5"}))->format == Ktx2Format::Bc5Unorm);
    CHECK_FALSE(cook::ParseCookTextureArgs(Args({"a", "b", "--bc4", "--srgb"})).has_value());
    CHECK_FALSE(cook::ParseCookTextureArgs(Args({"a", "b", "--srgb", "--linear"})).has_value());
  }

  TEST_CASE("Depfile rewrite keeps escaped paths and replaces the temporary target") {
    const auto deps = cook::ParseDepfile(
        "out\\ x.tmp: C\\:\\\\dir\\ a\\\\a\\#b\\ $$x.slang C:/inc/common.slang \\\n"
        "  C:/inc/common.slang C:/inc/hdr.slang\n");
    REQUIRE(deps.has_value());
    REQUIRE(deps->size() == 3u);
    CHECK((*deps)[0] == "C:\\dir a\\a#b $x.slang");
    CHECK((*deps)[1] == "C:/inc/common.slang");
    CHECK((*deps)[2] == "C:/inc/hdr.slang");

    const std::string written = cook::FormatDepfile("C:/o u t/a.spv", {"/s/a#b $x.slang"});
    CHECK(written == "C:/o\\ u\\ t/a.spv: /s/a\\#b\\ $$x.slang\n");
    const auto reread = cook::ParseDepfile(written);
    REQUIRE(reread.has_value());
    CHECK(reread->front() == "/s/a#b $x.slang");

    CHECK_FALSE(cook::ParseDepfile("target:\n").has_value());
    CHECK_FALSE(cook::ParseDepfile("").has_value());
  }

  TEST_CASE("WriteFileAtomic replaces the destination and leaves no temporary behind") {
    const ScopedCookDir dir;
    const std::filesystem::path out = dir.path / "nested" / "file.bin";
    REQUIRE(cook::WriteTextAtomic(out, "first").has_value());
    REQUIRE(cook::WriteTextAtomic(out, "second").has_value());
    const auto bytes = cook::ReadFileBytes(out);
    REQUIRE(bytes.has_value());
    CHECK(std::string(bytes->begin(), bytes->end()) == "second");
    std::size_t entries = 0u;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(out.parent_path(), ec), end; it != end;
         it.increment(ec)) {
      ++entries;
    }
    CHECK(entries == 1u);
  }

  TEST_CASE("SPIR-V reflection reports uniform and push-constant block sizes") {
    /* struct Push { float4x4 model; float fade; };            68 bytes
     * struct Frame { float4 camera; float4 planes[3]; };       64 bytes, in a bindless array */
    std::vector<u32> words = {0x07230203u, 0x00010600u, 0u, 32u, 0u};
    OpName(words, 6u, "Push_natural");
    OpName(words, 9u, "Frame_std140");
    OpName(words, 13u, "pc");
    Op(words, 72u, {6u, 0u, 35u, 0u}); /* Offset */
    Op(words, 72u, {6u, 0u, 7u, 16u}); /* MatrixStride */
    Op(words, 72u, {6u, 0u, 5u});      /* ColMajor */
    Op(words, 72u, {6u, 1u, 35u, 64u});
    Op(words, 71u, {6u, 2u});      /* Block */
    Op(words, 71u, {8u, 6u, 16u}); /* ArrayStride */
    Op(words, 72u, {9u, 0u, 35u, 0u});
    Op(words, 72u, {9u, 1u, 35u, 16u});
    Op(words, 71u, {9u, 2u});
    Op(words, 71u, {12u, 34u, 0u}); /* DescriptorSet */
    Op(words, 71u, {12u, 33u, 3u}); /* Binding */
    Op(words, 22u, {1u, 32u});      /* float */
    Op(words, 23u, {2u, 1u, 4u});   /* float4 */
    Op(words, 24u, {3u, 2u, 4u});   /* float4x4 */
    Op(words, 21u, {4u, 32u, 0u});  /* uint */
    Op(words, 43u, {4u, 5u, 3u});   /* 3u */
    Op(words, 30u, {6u, 3u, 1u});   /* Push */
    Op(words, 32u, {7u, 9u, 6u});   /* PushConstant pointer */
    Op(words, 28u, {8u, 2u, 5u});   /* float4[3] */
    Op(words, 30u, {9u, 2u, 8u});   /* Frame */
    Op(words, 29u, {10u, 9u});      /* Frame[] */
    Op(words, 32u, {11u, 2u, 10u}); /* Uniform pointer */
    Op(words, 59u, {11u, 12u, 2u});
    Op(words, 59u, {7u, 13u, 9u});

    const std::span<const u8> spirv(reinterpret_cast<const u8 *>(words.data()), words.size() * 4u);
    const auto text = cook::ReflectSpirv(spirv);
    REQUIRE(text.has_value());
    const auto json = JsonValue::Parse(*text);
    REQUIRE(json.has_value());

    const JsonView push = json->Find("push_constants")->At(0u);
    CHECK(*push.Find("size")->AsU64() == 68u);
    CHECK(*push.Find("type_name")->AsString() == "Push");
    const JsonView frame = json->Find("bindings")->At(0u);
    CHECK(*frame.Find("size")->AsU64() == 64u);
    CHECK(*frame.Find("type_name")->AsString() == "Frame");
    CHECK(*frame.Find("binding")->AsU64() == 3u);

    CHECK_FALSE(cook::ReflectSpirv(spirv.first(19u)).has_value());
    CHECK_FALSE(cook::ReflectSpirv(spirv.first(spirv.size() - 4u)).has_value());
    words[0] = 0u;
    CHECK_FALSE(cook::ReflectSpirv(spirv).has_value());
  }

#if defined(MOSAIC_ENABLE_GFX)
  TEST_CASE("LoadTexture2D uploads cooked KTX2 and plain images through Assets") {
    const ScopedCookDir dir;
    const std::string manifest = R"J({"id":"cooked","version":"1.0.0","host_api":")J" +
                                 ToString(HostApiRange()) + R"J(","load_order":1})J";
    REQUIRE(cook::WriteTextAtomic(dir.path / "pack.json", manifest).has_value());

    const auto cooked = cook::CookKtx2(Checker(8u, 8u), Ktx2Format::Bc7Srgb, true);
    REQUIRE(cooked.has_value());
    REQUIRE(cook::WriteFileAtomic(dir.path / "assets" / "checker.ktx2", cooked->ktx2).has_value());
    /* A 4x4 uncompressed 32-bit TGA. */
    std::vector<u8> tga = {0u, 0u, 2u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 4u, 0u, 4u, 0u, 32u, 8u};
    tga.resize(tga.size() + 4u * 4u * 4u, 0x7Fu);
    REQUIRE(cook::WriteFileAtomic(dir.path / "assets" / "plain.tga", tga).has_value());

    Assets assets_fs;
    REQUIRE(assets_fs.MountPack(dir.path.string()).has_value());

    auto device = rhi::RhiDevice::Create({.presentation_window = {}, .validation = false});
    if (!device) {
#if defined(MOSAIC_RHI_IS_NULL) && MOSAIC_RHI_IS_NULL
      REQUIRE_MESSAGE(device.has_value(),
                      "Null RHI RhiDevice::Create failed: ", device.error().message);
#else
      MESSAGE("Skipping: no RHI device: ", device.error().message);
      return;
#endif
    }
    auto uploader = gfx::StagingUploader::Create(**device);
    REQUIRE(uploader.has_value());
    auto encoder = (*device)->BeginCommands(rhi::QueueType::Graphics);
    REQUIRE(encoder.has_value());

    auto compressed =
        gfx::LoadTexture2D(**device, *uploader, *encoder, assets_fs, "assets/checker.ktx2");
    REQUIRE(compressed.has_value());
    CHECK(compressed->width == 8u);
    CHECK(compressed->mip_levels == 4u);
    CHECK(compressed->bindless_slot != 0u);

    auto image = gfx::LoadTexture2D(**device, *uploader, *encoder, assets_fs, "assets/plain.tga");
    REQUIRE(image.has_value());
    CHECK(image->mip_levels == 3u);

    CHECK_FALSE(gfx::LoadTexture2D(**device, *uploader, *encoder, assets_fs, "assets/missing.ktx2")
                    .has_value());
    CHECK_FALSE(
        gfx::LoadTexture2D(**device, *uploader, *encoder, assets_fs, "pack.json").has_value());

    const auto point = (*device)->Submit(std::move(*encoder));
    REQUIRE(point.has_value());
    REQUIRE((*device)->Wait(*point).has_value());
    gfx::DestroyTexture2D(**device, *compressed);
    gfx::DestroyTexture2D(**device, *image);
  }
#endif

  TEST_CASE("cook-mesh output loads as the mesh it was given") {
    const assets::LoadedMesh source = SkinnedQuad();
    const auto glb = cook::EncodeGlb(source);
    REQUIRE_MESSAGE(glb.has_value(), (glb ? "" : glb.error().message));
    CHECK(glb->size() % 4u == 0u);
    CHECK(Le32(*glb, 8u) == glb->size());
    CHECK(Le32(*glb, 12u) % 4u == 0u);
    CHECK(*cook::EncodeGlb(source) == *glb);

    const auto cooked = assets::LoadMeshFromMemory(*glb);
    REQUIRE_MESSAGE(cooked.has_value(), (cooked ? "" : cooked.error().message));
    REQUIRE(cooked->skeleton.has_value());
    CheckSameMesh(source, *cooked);
    CheckSameSkeleton(*source.skeleton, *cooked->skeleton);
    CHECK(NearMat(cooked->skeleton->inverse_bind_matrices[1],
                  source.skeleton->inverse_bind_matrices[1]));
    CheckSamePoses(*source.skeleton, source.clips, cooked->clips);
  }

  TEST_CASE("cook-mesh rejects a skeleton that is not one tree listed parent first") {
    assets::LoadedMesh mesh = SkinnedQuad();
    mesh.skeleton->parent_indices = {-1, -1};
    CHECK_FALSE(cook::EncodeGlb(mesh).has_value());
    CHECK_FALSE(cook::EncodeGlb(assets::LoadedMesh{}).has_value());
  }

  TEST_CASE("cook-mesh keeps a skinned FBX character and an animation-only FBX") {
    const auto character = assets::LoadMeshFromFile(MixamoFixture("character.fbx"));
    if (!character && character.error().category == ErrorCategory::UnsupportedFormat) {
      return; /* built without the source importers */
    }
    REQUIRE_MESSAGE(character.has_value(), (character ? "" : character.error().message));
    REQUIRE(character->skeleton.has_value());
    const assets::SkeletonAsset &skeleton = *character->skeleton;

    const auto glb = cook::EncodeGlb(*character);
    REQUIRE_MESSAGE(glb.has_value(), (glb ? "" : glb.error().message));
    const auto cooked = assets::LoadMeshFromMemory(*glb);
    REQUIRE_MESSAGE(cooked.has_value(), (cooked ? "" : cooked.error().message));
    REQUIRE(cooked->skeleton.has_value());
    CheckSameMesh(*character, *cooked);
    CheckSameSkeleton(skeleton, *cooked->skeleton);
    for (u32 j = 0u; j < skeleton.JointCount(); ++j) {
      CHECK(NearMat(cooked->skeleton->inverse_bind_matrices[j], skeleton.inverse_bind_matrices[j]));
    }
    CheckSamePoses(skeleton, character->clips, cooked->clips);

    const auto walk = assets::LoadAnimationClipsFromFile(MixamoFixture("walk.fbx"), skeleton);
    REQUIRE_MESSAGE(walk.has_value(), (walk ? "" : walk.error().message));
    assets::LoadedMesh animation;
    animation.skeleton = skeleton;
    animation.clips = *walk;
    const auto walk_glb = cook::EncodeGlb(animation);
    REQUIRE_MESSAGE(walk_glb.has_value(), (walk_glb ? "" : walk_glb.error().message));
    const auto reloaded = assets::LoadAnimationClipsFromMemory(*walk_glb, skeleton);
    REQUIRE_MESSAGE(reloaded.has_value(), (reloaded ? "" : reloaded.error().message));
    CheckSamePoses(skeleton, *walk, *reloaded);
  }

  TEST_CASE("ReflectSpirv emits type_name and stride size for StorageBuffer runtime arrays") {
    std::vector<u32> words = {0x07230203u, 0x00010500u, 0u, 10u, 0u};
    const auto op = [&](u16 opcode, std::initializer_list<u32> args) {
      words.push_back((static_cast<u32>(args.size() + 1u) << 16u) | opcode);
      for (u32 a : args) {
        words.push_back(a);
      }
    };
    /* OpName %2 "Elem_scalar" */
    words.push_back((5u << 16u) | 5u);
    words.push_back(2u);
    words.push_back(0x6D656C45u);
    words.push_back(0x6163735Fu);
    words.push_back(0x0072616Cu);
    op(71u, {3u, 6u, 16u});     /* OpDecorate %3 ArrayStride 16 */
    op(71u, {4u, 2u});          /* OpDecorate %4 Block */
    op(72u, {4u, 0u, 35u, 0u}); /* OpMemberDecorate %4 0 Offset 0 */
    op(71u, {6u, 34u, 0u});     /* OpDecorate %6 DescriptorSet 0 */
    op(71u, {6u, 33u, 2u});     /* OpDecorate %6 Binding 2 */
    op(22u, {1u, 32u});         /* %1 = OpTypeFloat 32 */
    op(23u, {2u, 1u, 4u});      /* %2 = OpTypeVector %1 4 */
    op(29u, {3u, 2u});          /* %3 = OpTypeRuntimeArray %2 */
    op(30u, {4u, 3u});          /* %4 = OpTypeStruct %3 */
    op(32u, {5u, 12u, 4u});     /* %5 = OpTypePointer StorageBuffer %4 */
    op(59u, {5u, 6u, 12u});     /* %6 = OpVariable %5 StorageBuffer */

    const std::span<const u8> bytes(reinterpret_cast<const u8 *>(words.data()),
                                    words.size() * sizeof(u32));
    const auto reflected = cook::ReflectSpirv(bytes);
    REQUIRE_MESSAGE(reflected.has_value(), (reflected ? "" : reflected.error().message));
    CHECK((reflected->contains("\"type_name\": \"Elem\"") ||
           reflected->contains("\"type_name\":\"Elem\"")));
    CHECK((reflected->contains("\"size\": 16") || reflected->contains("\"size\":16")));
  }

  TEST_CASE("ReflectSpirv memoizes 32-deep binary-DAG structs without exponential blowup") {
    std::vector<u32> words = {0x07230203u, 0x00010500u, 0u, 128u, 0u};
    const auto op = [&](u32 code, std::initializer_list<u32> operands) {
      words.push_back((static_cast<u32>(operands.size() + 1u) << 16u) | code);
      words.insert(words.end(), operands.begin(), operands.end());
    };

    /* Build a 31-level DAG: %1 = float, %2..%32 = struct { prev, prev }.
       Without memoization, TypeTable::Size() would visit ~2^31 nodes. */
    op(22u, {1u, 32u}); /* %1 = OpTypeFloat 32 */
    for (u32 lvl = 2u; lvl <= 31u; ++lvl) {
      op(72u, {lvl, 0u, 35u, 0u}); /* OpMemberDecorate %lvl 0 Offset 0 */
      op(72u, {lvl, 1u, 35u, 4u}); /* OpMemberDecorate %lvl 1 Offset 4 */
      op(30u, {lvl, lvl - 1u, lvl - 1u});
    }
    const u32 root_struct = 31u;
    op(71u, {root_struct, 2u}); /* OpDecorate %31 Block */
    op(71u, {40u, 34u, 0u});    /* OpDecorate %40 DescriptorSet 0 */
    op(71u, {40u, 33u, 0u});    /* OpDecorate %40 Binding 0 */
    op(32u, {39u, 2u, root_struct});
    op(59u, {39u, 40u, 2u});

    const std::span<const u8> bytes(reinterpret_cast<const u8 *>(words.data()),
                                    words.size() * sizeof(u32));
    const auto t0 = std::chrono::steady_clock::now();
    const auto reflected = cook::ReflectSpirv(bytes);
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();
    REQUIRE_MESSAGE(reflected.has_value(), (reflected ? "" : reflected.error().message));
    CHECK(elapsed_ms < 1000);
  }

  TEST_CASE("cook::ReadFileBytes rejects directories cleanly") {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "mosaic_cook_read_dir_test";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    REQUIRE_FALSE(ec);

    const auto res = cook::ReadFileBytes(dir);
    CHECK_FALSE(res.has_value());
    CHECK(res.error().category == ErrorCategory::InvalidArgument);

    std::filesystem::remove_all(dir, ec);
  }

  TEST_CASE("cook::CookKtx2 rejects overflow and excessive image dimensions") {
    assets::DecodedImage img{};
    img.channels = 4u;
    img.pixels.assign(64u, 255u);

    img.width = 0x10000u;
    img.height = 0x10000u;
    const auto r1 = cook::CookKtx2(img, cook::Ktx2Format::Bc7Unorm, false);
    CHECK_FALSE(r1.has_value());
    CHECK(r1.error().category == ErrorCategory::InvalidArgument);

    img.width = assets::kMaxImageDimension + 1u;
    img.height = 4u;
    const auto r2 = cook::CookKtx2(img, cook::Ktx2Format::Bc7Srgb, true);
    CHECK_FALSE(r2.has_value());
    CHECK(r2.error().category == ErrorCategory::InvalidArgument);
  }

} /* TEST_SUITE("MosaicCook") */
